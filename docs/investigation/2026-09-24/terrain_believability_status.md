# Terrain believability — THE LIVING STATUS of point 8

> **A LIVING DOCUMENT (ruling B6, 2026-09-24).**
> - **Update rule.** Every change that touches an item in this file updates this file IN THE SAME CHANGE: flip
>   the state, correct each number that moved, and add one line to the change log (§12). A reader must never be
>   misled by this file. When the code and this file disagree, the code wins and this file is the defect.
> - **Delete rule.** Delete this file when every step in §8 is done and the owner gave G-LOOK. The rulings
>   (`docs/design/owner_decisions_*.md`) and `docs/design/DEFERRED.md` (D-TERRAIN-8, D-TERRAIN-9) keep the history.
> - **Written** 2026-09-24 on branch `game` at `e69ed91`: GENERATOR_VERSION 19 (`crates/terrain/src/tag.rs:174`),
>   ARTIFACT_VERSION 7 (`crates/terrain/src/artifact.rs:77`). **Updated for step 2** (2026-09-25, on `a985e5c` plus
>   the uncommitted step-2 change): GENERATOR_VERSION 20, ARTIFACT_VERSION 8, `PROTO_MINOR` unchanged. **Updated for step 2b**
>   (2026-09-25, on `4442fa7` plus the uncommitted step-2b change): GENERATOR_VERSION 21, ARTIFACT_VERSION 9, `PROTO_MINOR`
>   unchanged.
> - **How it was made.** Nine read-only agents (workflow `wf_1780e367-7e9`): five readers, one synthesis, and one
>   skeptic per complaint who tried to refute each cause from the code. The key lines were then read again by hand.
>   Nothing was built and nothing was measured for this file.
> - **Marks.** `path:line` = read in the code. DOC = a number from a ruling file, not re-measured. ARITH = hand
>   arithmetic. UNMEASURED = nobody printed it.

---

## 1. The owner's words and the target

The owner flew the home planet (2026-09-24) and said the terrain is not believable:

1. **The dunes** — *"the land look like dunes everywhere"*.
2. **The teeth** — *"shores are squared like teeth"*.
3. **The water positions** — *"water positions for lake and rivers is not believable"*.

**THE TARGET PICTURE** — *"we need to have this quality of the terrain and world"*, and *"please make sure that
visually we are moving towards this target picture"* (ruling B6). The picture is the owner's photograph of a
Crimson Desert vista, kept OUTSIDE the repo at `/Users/maxim/Downloads/crimson desert.jpeg` (the repo is public, and
the picture is a photograph of a commercial game). It is read as numbers in
`docs/investigation/2026-09-08/landforms/01_reference_target.md` §2, and its skyline is traced by our own rule in
`docs/investigation/2026-09-08/landforms/11_reference_trace.md`. §9 of this file is the checklist that keeps every
step pointed at it.

**Example.** From a stone pillar, the reference shows snow on a ridged range 30–60 km away, valleys 1–5 km apart
that join into drainage, forest over whole hillsides, and one lake in a valley. On the home planet today, a pilot at
120 km sees sand-coloured ripples, a coast of straight 8 km steps, and square ponds.

---

## 2. The short answer

- The arc stands inside 8d. Ruling B1 holds 8e until the owner says the belt, the coast and a plain look like a
  planet.
- **One root under all three complaints:** the solve knows the ground only on nodes 8 192 m apart. Every hill,
  valley, shore and lake edge under that node is either noise (the ground) or a whole node square (the water).
- The cure for the dunes (B2 step 4, the drawn rivers) was built and then RETIRED by W16. Its successor, the
  survey's R2 (one eroded level shipped in the artifact), is NOT built. Only its bench (R1) exists.
- **Step 1 MEASURED all three (2026-09-24, generator 19; the lines in `step1_census_gen19.txt`):** the shipped belt
  holds 2.84 closed basins ≥ 10 m deep per 100 km² against the solve's 0.003, with Hack's n = 0.22 (RED); the drawn
  shore stands a median 2.9 km off the ground's own waterline with a median 309 m wall on it; 345 of 506 lakes vanish
  whole at the rung 9 → 10 swap, and 21 130 of 37 966 rivers end in a dry closed basin (§5–§7 "MEASURED").
- **Step 2 BUILT (2026-09-25, generator 20; ruling B7; the lines in `step2_census_gen20.txt`; NOT committed):** the sea
  is the CONNECTED ocean and a pocket is a closed basin; every hollow takes its whole watershed and passes its overflow
  on; the discharge is the runoff over the final receivers; a small lake keeps its level at pyramid level 1. MEASURED:
  lakes 3.51 % of the land (was 0.068 %), 0 lakes change at the rung 9 → 10 swap (was 427 of 506), 0 lip columns (was
  3 753), the discharge row agrees with its tree at every node (was 1 304 002 off), 0 pocket nodes drawn as sea (was
  59 470). NEW REDS it exposed (§4, §7): G-RIVER-DESCENT (3 430 trunk steps rise inside filled hollows), G-GRID worse
  (1.484 against 1.284) on the filled pockets' flats, G-RUNG-HOLD (19 columns at 9 → 10; 5 after the review fixes),
  and far-rung lake losses at 14 → 15 and 15 → 16.
- **Step 2's review fixes (2026-09-25, NOT committed; §7 "MEASURED (step 2's review fixes)"):** a pocket's dry floor is
  its own side word (the coast mask's word 2), so no pocket floor is lifted into a mesa at any rung (G-POCKET-HELD 0 of
  60 383 columns); a far chunk waits for the coast mask; a floor under the sea is no beach; the connected sea states
  an answer that does not balance; the cascade skips full rings; the lakes' sea fixed point has its own tests. The
  discharge row still carries 1 607 km³/yr to the sea that the budget holds (ROW-OUT-OF-CLOSED-HOLLOWS): the owner's
  word on question 3 B is owed. (Given in B8 item 2; built as step 2b below.)
- **Step 2b BUILT (2026-09-25, generator 21, artifact 9; ruling B8 item 2; the lines in `step2b_census.txt`; NOT
  committed):** the shipped receivers are THE WATER'S OWN WAY and the discharge row is THE BUDGET'S OWN WATER (§7 W10,
  W11). MEASURED: G-RIVER-DESCENT 0 rising steps (was 3 430); the row into the sea is the cascade's to the unit,
  3 851.69 km³/yr (was 5 447.10 against 3 839.73); 0 of 2 571 closed hollows that meet the sea leak (was 4 544 of
  5 322); every closed body's ends carry what it holds (ROW-HELD 0 of 6 408); W10-DISCHARGE-TREE 0. The solved ground
  did not move (0 of 8 871 936 heights, `artifact_diff`). THE ROW IS EXACT because the cascade now pours by the
  saddle's steepest open side and follows the ground from a saddle toward the sea (plan questions 1 and 2, choice A):
  MEASURED, the variant with only those two (V3, `step2b_census.txt`) is already exact. Beside them a flat is swept from its drains
  (question 3, choice A) — for item 1's flat directions and to close the 8 795 leaves of zero depth (pit at the
  spill's height) that held 462.7 km³/yr on flats that drain, NOT for the row — and a node at its hollow's spill height costs that hollow nothing (a law
  the plan did not name; §7 W11). ★ **THE PLAN'S STOP CONDITION TRIPPED:** G-LAKE-SHARE **4.828 %** against the 4 %
  ceiling (3.510 % at generator 20) — the owner's word before any commit (§11 item 10). ★ **AND ITEM 1's FLAT LAW IS
  NOT MET** (found by the review, 2026-09-25): the directions over a filled flat and across a spilling lake lean on the
  lattice — G-GRID-VALLEYS-BY-CLASS flats 1.470 and spilling lakes 1.553 against ~1.006, G-LAKE-WALK 14.07° against
  test T9's 12°, both RED; like for like against V3 the flat sweep made G-GRID-VALLEYS WORSE (1.093 → 1.205; the
  1.484 of generator 20 is the routing's tree, not a control) (§11 item 11).
- ★ **NOW (2026-10-04): THE GROUND STEP'S PHASES 1 AND 2 BUILT, NOT COMMITTED (generator 24; rulings B52–B53; the census
  `docs/investigation/2026-10-04/phase2_census.txt`; the change log §12).** The game's own solve runs every ruled law of the
  belts' bench (the critical wedges, the landscape's time, the joint law on the mixed axis, the water's own paths, the
  limits as law); its readings match the bench's ruled case (land 24.16 %, mountains 5.33 %, the old plains 611 / 361 m).
  OPEN: THE CONVERGENCE GATE (B39) fails at 214 passes on the plains / tablelands and the old plains' heights — ★ ITS
  CAUSE (2026-10-05): the sweeps converge, the routing interval does not; the water's own paths carry it (without them the
  gate passes); a defect found and CURED in the game (17 % of all the rock the rivers cut vanished past the closed
  hollows' spills — now a hollow full of rock passes the rest on and the rock is kept exactly), yet the gate still fails:
  the drainage of freshly raised land integrates faster when the routing comes oftener (closed area 7 against 10–16
  million km² in 3.0–4.5 Gyr), so the old plains stand about 100 m higher on the coarse axis; with the rock kept the heights
  agree from 414 to 814 passes, but the plains' share carries its own noise of about 2.6 points at one resolution (the
  chaos test: the axis's last pass 4 % longer) — the drainage layout of the young plateaus is sensitive. ★ B54 ANSWERED
  BY MEASUREMENT (2026-10-05, the census's gate section items 12–14): a second rock defect (an endless loop past full
  hollows) CURED — the rest passes each hollow once, no rock lost (0 ways refused in six runs); THE SENSITIVITY IS NOT
  NUMERICAL (the twins' spread on the plains 1.4 / 1.6 / 5.0 points at 214 / 414 / 814 passes, plate 10's young plateau
  carrying it); UNDER THE NOISE RULE the gate FAILS 214 → 414 on the heights (land over 1 km −3 points, the old plains
  −11 / −17 %) and PASSES 414 → 814 on every reading — so the solve's axis is 414 passes (B39), its first solve about
  1.6 times as long; the owner's word on that price owed before the pins move. THE BAND (L0) is passed on
  the home planet and the moon, and it is VISIBLE — the summits over the band's top are cut into walls, cracks and lids
  (MEASURED on the pictures' probe; CURED by B55, the band from the artifact's head); the owner's one look (B53).
- ★ **NOW (2026-10-09): GENERATOR 26 CLOSES BY A FIXED LIST (rulings B69, B72).** Generator 26 is committed (`10cf407`)
  but not pinned. Its list: the cure (the sea and the climate every pass — BUILT 2026-10-09), the pins from the game's own
  solve, the faster solve (the flood, the lakes' hierarchy and the deposit on all cores, the same bytes), the release pin
  gate on it, the coverage gate once, the clean timing on the owner's word, then the census and the pictures on three
  bodies for the owner's look. Then, on the owner's word, the move to Bevy 0.20 (B70), then R2's bake. The state of each
  item: the registry's entry GENERATOR 26 CLOSES BY A FIXED LIST and the change log (§12).
- ★ **NOW (2026-10-10): RULING B75 — LOOK FIRST.** Generator 26 is CLOSED on the owner's window look ("VERY far from
  believable terrain"; the worst: the shapes, the surface, no water and no cover). Next, together: R2's small first slice
  (one region eroded at 1 km on the bench, a shaded picture) and a first surface look by law (rock on the steep ground,
  soil in hollows, snow by the climate law). Bevy 0.20 waits. Checks by look; heavy gates only on the owner's word.
- ★ **NOW (2026-11-02): RULING B174 — THE MOVE TO BEVY 0.20.1 IN ONE STEP** (the migration design's S0 first, then the before
  record; checks by B74), and BESIDE IT THE SURFACE DESIGN (photoreal textures from the start, the substance and cover laws in
  the one generator, trees and rocks as art assets; documents only, reviewed).

---

## 3. Where point 8 stands (code-verified)

| stage | state | evidence |
|---|---|---|
| 8a the spectrum | BUILT. The ridged band is ISOTROPIC. The flow stretch that the code promises to 8c is NOT built. | `terrain/src/body.rs:52-137`, `:128-130`; `recipe/src/height.rs:439-446` |
| 8b the charter | BUILT. The T8 asks are ASSUMED. | `physics/src/worldgen/charter.rs` |
| 8s the sky | BUILT (the air, the aerial perspective). The sun's shadow map is OFF when the eye stands more than 3.5 km over the highest ground the body can have. | `client-render/src/terrain.rs:109`, `:3339-3353` |
| 8c the solve | BUILT (C1–C5): 40 passes on the 8 192 m lattice, 1 216 nodes a face edge, 8 871 936 nodes. C6 (the owner's look) owed. | `terrain/src/solve.rs:1505-1720`; `terrain/src/macro_lattice.rs:48` |
| 8d W4-1 each bed's hardness | BUILT. The cap share (a half) is ASSUMED (W5). | `recipe/src/terrace.rs:152` |
| 8d W4-2 the province word | BUILT. The solve reads the erodibility; the column kernel does not. | `terrain/src/land.rs:483`; `terrain/src/strata.rs:214`; `terrain/src/solve.rs:980` |
| B2-1 the lakes from a budget | BUILT; ★ the WATERSHED and the CASCADE by plan step 2 (Fill–Spill–Merge; §7 W3, W4 cured, generator 20). ★ Step 2b (generator 21): the shipped receivers and the row follow the budget's own water, the cascade pours by the saddle's steepest open side, a flat is swept from its drains (§7 W11). | `terrain/src/lakes.rs` `budget`, `descent`, `cascade`, `open_side`, `flats`, `water_tree`; `terrain/src/solve.rs` `follow_the_water` |
| B2-2 the summer ice line, the crater age | BUILT. No drawn reader reads the ice bit; the snow in the pictures comes from the placeholder biome. | `terrain/src/climate.rs:560`; `terrain/src/craters.rs:360`; `recipe/src/height.rs:501-529` |
| B2-3 the flats, the scratch instruments | PARTIAL. Flats by summed chord; ★ since step 2b the ground's own flats are swept from their drains and a spilling lake is crossed by Rho8's split; ★ since generator 23 (phase 1) a dry flat steps down Barnes' two fields as one potential (`lakes::downhill`, `step_along`), a lake keeps its straight walk (T9). D8 stays. G-GRID RED (gen 23: 1.282 in all; by class the dry ground 1.342, the flats 1.312, the spilling lakes 1.646; gen 22: 1.205; 1.414 / 1.470 / 1.553). | `terrain/src/solve.rs:784-934`; `bins/src/grid_bias.rs` |
| B2-4 the river lines, the carve, the floodplain | BUILT, THEN RETIRED (W16.1). The width law has no caller outside its tests. R1 is a bench. R2, R3 NOT built. | `terrain/src/river.rs:1-26`; `recipe/src/amplify.rs:1-6` |
| B2-5 the lake side word | BUILT (two bits a node); ★ the level-1 word keeps a lone lake (`block_water`, step 2 part 5). The lake's EDGE law (W6) and the sea's shore off the node squares are OWED. | `terrain/src/artifact.rs` `coast_side`, `sample_side`, `block_water` |
| W18 the water sheet | BUILT (client geometry; it draws what the columns say). | `terrain/src/position.rs:271-499` |
| 8d the authored override | NOT BUILT. | no code |
| 8e biome and soil | NOT BUILT. ★ Since 2026-10-10 the FIRST SURFACE LOOK paints bare rock by the soil's critical slope, soil, and snow over the summer's freezing line from a three-colour table (`vd_terrain::surface`, `vd_client::surface`, the fade shader); biomes, rock kinds, soil colour by climate and the cover are not built (ruling B98: next). | `terrain/src/surface.rs`; `client/src/surface.rs`; `client-render/src/ladder_fade.wgsl` |
| 8f the third dimension (cliffs, overhangs) | NOT BUILT. | no code |
| 8o the ocean | NOT BUILT. The water is one colour, `srgb(0.06, 0.24, 0.42)`. | `client-render/src/terrain.rs:2034` |

**Example.** The shard solves the home planet once, on 8 871 936 nodes. The client adds the fine octaves over that
field. What the solve knows stops at the node. Under the node, only the noise stands.

### 3a. THE CLIENT READ THE EYE'S GROUND FROM THE RECIPE, NOT FROM THE ARTIFACT (found and cured 2026-09-24)

Found on the reference stand's first flight: the eye stood 400 m over the solved ground (8 306 m over the ladder
radius), yet the stamp said 7 054 m, the horizon 299 km (the truth ~71 km) and the finest rung drawn was 3. The ladder's
descent (`client/src/ladder_view.rs` `wanted`), its band probe, the eye's ground truth (`client/src/chunks.rs`
`eye_surface`, the HUD and the stamp) and the ruler (`ruler_on_surface`) all read `vd_terrain::height::height_m(body,
dir, 0)` — the recipe's OWN relief, which the artifact REPLACED — even while the client held the artifact. On the
reference stand the two stood 6.6 km apart; on the belt the eye read 155 km over the recipe while it stood 150 km over
the ground; wherever the solve lowered the ground the error runs the other way.

**CURED, then REVIEWED and reworked, committed 2026-09-24** (workflow `wf_dca58f2b-13d`, three lenses, a skeptic per finding):
- `vd_terrain::height::drawn_height_field_m` is THE SURFACE THE CHUNKS DRAW: the ground over its water, the water sheet's
  own radius under it (`position::water_radius`, the sheet's one rule) — because over the sea the chunks drop the floor
  and draw the sheet, and the first cure read the FLOOR there (up to ~7 km under a hull over the deep sea: the review's
  confirmed medium finding). A terrain test walks the moon's stated coast: dry columns read the ground, wet ones the sheet.
- `vd_client::chunks::drawn_field_m(body, artifact, dir, rung)`: the recipe for a realm with no artifact (or a body with
  no macro lattice); else the field the rung reads, else the finest whole pyramid level held; `None` where nothing is drawn
  yet. `drawn_surface_m` is it at rung 0 with the recipe as a STAND-IN for the head-only window (so the ladder never
  releases the realm's chunks); the ruler plants NO ball where nothing is drawn.
- `LadderView::wanted` and `probe`, `eye_surface` (the HUD and the stamp) and `ruler_on_surface` read it; the renderer
  passes each realm's artifact; the ruler's cache is keyed on the realm, the reach and the artifact's head and epoch (it
  kept a ball from before the tiles landed on a still stand: confirmed).
- Tests (vd-client 334 pass, vd-terrain 211 pass, clippy `-D warnings` clean on terrain, client, render and bins): every
  cache state with discriminating readings; the ruler on the tiles, the recipe, the level and nowhere for a head alone;
  AND TWO GUARDS OF THE DEFECT ITSELF — the ladder's altitude and the probe's horizon read over the drawn ground, and an
  eye on the moon's most-raised solved stand asks rung 0 where the recipe's reading asks a coarser ring.
- OWED: the ruler's march now reads the whole field per sample (the review's arithmetic: ~3-6 µs a sample, up to ~12-25 ms
  on a frame whose camera moves, capture mode only — the probe build), UNMEASURED; the cure is one field and charter per
  march and a node memo, measured on the stamp's work row. And the visible depth: the sheet stands where the extractor's
  step cuts the floor today; 8o's clarity moves it, and this seam must follow.
- ★ PROVEN IN FLIGHT (2026-09-24 19:17, the reference stand, the rebuilt client, `pictures/reference_after_eye_fix.png`):

  | the stamp | before | after |
  |---|---|---|
  | the ground under the eye, over the ladder radius | 1 654 m (the recipe) | **8 306 m** (the solved ground) |
  | the eye's altitude | 7 053.6 m | **401.5 m** |
  | the horizon | 299.2 km | **71.4 km** |
  | the rungs drawn | 3 – 11 | **0 – 9** |
  | the ruler | 31.7 km off at rung 6, buried under the solved ground | **2.06 km off at rung 2, on the drawn ground, its shadow cast** |

  No hole (`hole_columns` 0, `margin_missing` 0). The ladder now draws 16 962 chunks there against 10 410, the finer
  rungs it owed; the HEADLESS capture's frame read 45.6 ms against 22.2 ms (the shadow map is on at a true 400 m) — a
  capture frame, not the window's: the window's cost of the finer near rungs is UNMEASURED.

### 3b. THE DARK TEARS AT A RING'S FAR EDGE — CLOSED CAVES SHADED AS CAVES (found and cured 2026-09-24)

The owner, in the window after 3a, low over the belt's highland: *"the underneath of the first rung is visible when
flying"* — dark torn pieces along a line near the hull. 3a made rungs 0-2 appear there (the ladder had read the eye
6.6 km too high), and with them a defect the ladder always had at every ring's far edge.

MEASURED, one refutation at a time (the 494 m stand, `pictures`-style capture and probe):
- not the shadow: the dark rung-0 pixels at the edge stand with the shadows off (17 against 18) and with every chunk
  casting its own (18);
- not a skirt or a fold seen from behind: the ground material culls back faces (a hole, never a dark piece);
- not the ground's own geomorph: over 1.3 million ground vertices per band, no morph over 0.41 m and no shade turn
  over 3° (`bins/examples/morph_normal_probe.rs`);
- IT: `bins/examples/ray_speck.rs` casts the capture camera's own ray through the chunks the client builds, placed as
  the shader places them. At every speck the first kept front face is rung-0 GROUND in the right place (≤ 3 cm) but
  SHADED 47-75° off the vertical (lit −0.70 to +0.02 against the ground's +0.40), coincident with a correct copy;
  its corners stand 26-62 m UNDER the ground in the same column: a CAVE's own roof and walls. Rung 1 holds no cave
  there, so the cave's vertices morph onto the coarser FIELD — the ground — by design, and at the ring's far edge
  (956 m) the closed cave lay on the ground with its OWN normals and won the depth test in dark tears (and rung 1's
  at 1.9 km, rung 2's at 3.8 km — the pattern an older note in the code had recorded).

A first cure (close a cave TWO CELLS UNDER the field) was REFUTED by its own test: 100 steep-riser SURFACE vertices of
the test box also stand past the reach from the field, and it would have dented the ground. THE CURE (committed with
this file's next change): a vertex that morphs onto the coarser field takes the coarser surface's SHADE there — the
parent triangle its radial meets nearest the target within the reach, else the coarser field's own normal
(`vd_client::chunks::field_normal`) — so a closed cave shades like the ground it closes onto; no position moves.
MEASURED after, same stand, same sun: the dark rung-0 pixels at the far edge 18 → 0 (the 10 dark ground pixels left
are the ruler ball's own shadow edge, before and after); `ray_speck` on the former specks: lit +0.38 to +0.43.
Tests: the cave vertex of the morph-target test shades as the ground; the field normal faces out and answers nothing
for a head alone (vd-client 335 pass, clippy clean). ★ The owner's window test (2026-09-24): *"I don't see it in
the ring part"* — CONFIRMED.

### 3c. THE CRACKS IN FAST LOW FLIGHT — SKIRTS SHORTER THAN THE COARSER SINK (found and cured 2026-09-24)

The owner, after 3b: *"I see cracks from time to time, only when I fly veeeery low"* — a long straight dark line with
light bits, at 29 km/s and ~670 m. The window's samples: 400 to 2 450 wanted chunks URGENT at a time in that flight.
Where a finer chunk is still building, the coarser rung shows in its place SUNK under the finer ground by its sink, so
at the edge of a drawn finer chunk with a missing neighbour the ground steps down, and only the finer chunk's skirt
closes the step. MEASURED (`bins/examples/skirt_gap.rs`, the 494 m eye): the skirts hung two cells and the coarser
rung sank more, so the skirt bottoms stood OVER the sunk coarser ground by up to 1.50 m (rung 0), 3.37 m (1), 7.98 m
(2), 25.36 m (3) — the sink less the skirt, a crack a grazing eye sees into.

CURED: `vd_client::chunks::skirt_drop_m` — a skirt under a sky-facing edge hangs as deep as the coarser rung's sink
plus one cell (4.45 m, 9.25 m, 19.63 m, 47.98 m at rungs 0-3), never under two cells; the top rung two cells.
MEASURED after: 0 skirt bottoms over the sunk coarser ground at rungs 0-2 (worst 0.95 m, 1.88 m, 0.45 m UNDER it).

THE OWNER'S QUESTION — *"not break the future terrain editing?"* — answered and acted on. A skirt is client drawing
only: the block store, the server's collision and every edit read the shape, and an edit rebuilds its chunk and
skirts. But a skirt always hung radially DOWN, so under a cave's roof or a dug tunnel's ceiling at a chunk's border it
hung into open space as a curtain. Now a skirt hangs INTO THE ROCK its edge stands on: the deep drop down under a
sky-facing surface, only two cells UP over a ceiling. A first form (the deep drop both ways) was REFUTED by measurement:
ceiling skirts of rungs 2-3 rose up to 62 m toward the sky through shallow caves' roofs. MEASURED after: no skirt vertex
stands over its own drawn ground at any rung (the highest 4.44 m, 9.23 m, 16.13 m, 9.70 m UNDER it). Tests: the drop's
law at every rung and the top rung's two cells; a ceiling triangle's skirt rises and a ground's falls; every skirt of a
built box hangs the drop down or the ceiling's rise up (vd-client 337 pass, clippy clean). OWED for slice 9 (editing):
a ceiling skirt of two cells can still pierce a roof THINNER than two cells (a tunnel dug just under the ground) —
the cure is to clamp each skirt inside the solid cells of the chunk's own samples; and a pick (which block a player
points at) must read the shape, never the drawn mesh, because a skirt is not ground. ★ The owner's window flight
(2026-09-24): *"Yes, that is fixed"* — CONFIRMED.

**STILL OWED — THE PICTURE GATE IS STALE SINCE 8c.** `bins/tests/terrain_pictures.rs` (last changed at Step 22, before
the solve) seats its stands over the recipe's relief (`height_m(&body, dir, 0)`) and judges against references frozen
before the solve; on the solved world a "1.8 m" stand can stand kilometres under the ground. Its M8-4 recompute now
passes no artifact and keeps that meaning. Owed: seat the stands on the solved ground, recompute with the artifact,
and re-freeze the references under the owner's look. Whether it passes today is UNMEASURED.

---

## 4. The gates of ruling B3

★ **RULING B23 (2026-09-28): NO CAPS.** Every band in this table is now a READING that each step prints; a reading
outside its band is reported and never stops a step by itself. The owner's look (G-LOOK) is the judge.

| gate | state | last number |
|---|---|---|
| G-LAKE-SHARE | **RED since step 2b** (the owner's word owed, §11 item 10) | ★ gen 23 (phase 1: the smooth rebound's fresh hollows) **5.082 %**; **4.828 %** of the land (every node that is not the ocean; MEASURED gen 21); 3.510 % at gen 20, 0.068 % at gen 19. The attribution, MEASURED by census runs with one change at a time (§7 W11): the water's tree over gen 20's own budget 3.510 %; + the cascade's steepest open side 4.162 %; + the flats swept from their drains 4.741 %; + the brim 4.828 % |
| G-LAKE-COUNT | read, verdict not restated | **3 868 patches**, median 1 node, p90 11 nodes, the largest 12 562 nodes (843 022 km²) (MEASURED gen 21); 3 883 and 6 398 nodes at gen 20, 506 at gen 19; the power-law fit UNMEASURED |
| G-BASIN | GREEN | the water bodies DRY 5 127 (58.7 %), PARTIAL 1 281, SPILLING 2 319 over 10 694 leaves (the 8 795 leaves of zero depth are gone); the books EXACT: runoff 5 449.00 km³/yr = held 1 597.31 + to the ocean 3 851.69 + stranded 0 (MEASURED gen 21); gen 20: DRY 9 599, PARTIAL 1 549, SPILLING 5 839, 5 447.10 = 1 607.37 + 3 839.73 + 0 |
| G-ICE | GREEN as a law test | 11.29 % on the Earth-like charter (DOC W14.5); the home planet reads 3.74 % (MEASURED gen 21; 3.75 % at gen 20, 4.02 % at gen 19) |
| G-BUZZSAW | GREEN | 1 296 m (MEASURED gen 21; 1 295 m at gen 20, 1 316 m at gen 19) |
| G-CRATER | GREEN on the count | 1 668 (gen 20; 1 610 at gen 19) against ~190; the size floor 16.4 km (`terrain/src/craters.rs:104`) |
| G-GRID | **RED**; ★ step 2b's flat law NOT met (G-GRID-VALLEYS-BY-CLASS RED; ★ G-LAKE-WALK GREEN since generator 23, 8.48°; §11 item 11) | ★ gen 23 (phase 1, `docs/investigation/2026-10-04/phase1_census.txt`): valleys **1.282**, by class 1.342 / 1.312 / 1.646, the walk 8.48° (exact runs 18.4 %, the walks' lean 1.422 against the lakes' own lines 1.462). Gen 21–22: valleys **1.205** by the drainage-area rule, 1.139 by the step-1 rule, 1.337 outside the routing's filled hollows (MEASURED gen 21); by the water's class (G-GRID-VALLEYS-BY-CLASS, RED on the flats and the lakes): dry ground 1.414, on a flat of the ground 1.470, across a spilling lake 1.553; lakes 1.128 (947 patches). The aggregate reads under every class because the dry ground leans to the diagonals (45°, 135°) and the flats to the rows (0°, 90°), and the two cancel in one histogram. LIKE FOR LIKE (the attribution, one change at a time): without the flat sweep (V3) 1.093 / 1.124 / 1.132, with it (V2) 1.207 / 1.138 / 1.335 — the flat sweep made the lean WORSE. Gen 20: 1.484 / 1.522 / 1.306, lakes 1.112 (the routing's tree, not a control of step 2b's rule); gen 19: 1.284 against 1.006. THE WALK ACROSS A SPILLING LAKE (G-LAKE-WALK, six steps toward the spill, the planet's own T9): mean error 14.07° against the 12° bound, RED; exact runs 21.3 %, against the rule before the split 20.06° and 57.4 %; the walks lean 1.605, the lakes' own straight lines to their spills 1.425, so the step adds lean beyond the lakes' node-square shapes |
| G-HYPSO | GREEN on two humps; ★ RED on the age since generator 23 (0.766: the smooth rebound's fresh hollows under today's 8 large rebounds — read again with phase 2's cadence); NO BAND on the share over 1 000 m | ★ gen 23: humps at −9 244 m and +6 m, basin integral median **0.766** over 3 031 basins, 62.51 % of the land over 1 000 m. Gen 21–22: humps at −9 241 m and +9 m over the sea; basin integral median **0.590** (Strahler 0.35–0.60: at its top edge; since step 2b read from the solve's own `FullReport::integrals`, the erosion's routing tree, plan question 7); land 21.24 % of the surface, its mean +1 546 m; the sea floor's mean −6 911 m; 63.11 % of the land over 1 000 m (MEASURED gen 21; the same at gen 20 but the upper hump +8 m; 0.484, 21.41 %, +1 399 m, 55.12 % at gen 19) |
| G-RIVER | **GREEN** since step 2b (every river ends, no floor rises) | 6 101 heads (drainage-area rule): the ocean 3 745, a closed lake 1 442, a dry closed basin 914, a pocket drawn as sea 0, an end the budget does not name 0; **0 trunk steps rise** (MEASURED gen 21). The step-1 rule: 5 703 heads, 0 rising steps. Gen 20: 6 752 heads (3 513 / 1 588 / 1 651), 3 430 rising steps inside hollows the routing filled, the worst 4 987 m; gen 19: 37 966 heads, 0 rising steps |
| G-LOOK | **RED**, by the owner's word | the flight of 2026-09-24 |

Re-run at generator 19 on 2026-09-24 (step 1); every line is in `step1_census_gen19.txt`. NEW LINES, all RED where
they can be: W10-DISCHARGE-TREE 1 304 002 nodes; G-RUNG-LAKE 529 nodes / 427 patches; G-RUNG-LIP 3 753 columns on
116 nodes; the teeth and dunes lines in §5 and §6.

**Re-run at generator 20 on 2026-09-25 (step 2); every line is in `step2_census_gen20.txt`.** GREEN by construction and
MEASURED so: W10-DISCHARGE-TREE 0; G-RUNG-LAKE 0 nodes / 0 patches / 0 vanished at 9 → 10; G-RUNG-LIP 0; CHECK-OCEAN 0;
CHECK-POCKET-NOT-SEA 0; CHECK-BUDGET-CONSERVE exact. NEW LINES of step 2: G-RUNG-LAKE-LOST/MIXED/SHIFTED and G-RUNG-HOLD
at the swaps 9 → 10, 14 → 15 and 15 → 16 (§7 W6); G-RIVER by both river rules; G-GRID-VALLEYS by three river sets.
NEW LINES of step 2's review fixes (2026-09-25): G-POCKET-HELD and POCKET-MINORITY-HELD at rungs 9, 10, 13, 14, 15
and 16; ROW-OUT-OF-CLOSED-HOLLOWS; the fixed point's unsettled word; the cascade's walk length.

**Re-run at generator 21 on 2026-09-25 (step 2b); every line is in `step2b_census.txt`.** GREEN by construction and
MEASURED so: G-RIVER-DESCENT 0 (both river rules); W10-DISCHARGE-TREE 0 (the census's own sum over the shipped
receivers, less the sinks at the spills); ROW-SEA equal to the unit; ROW-OUT-OF-CLOSED-HOLLOWS 0 of 2 571; ROW-HELD 0
of 6 408 closed bodies; CHECK-DRY-FOLLOWS-DESCENT 0; CHECK-EXIT-AGREES 0; CHECK-TREE-CYCLIC 0 rings, 0 falls, 0 short
sinks. NEW LINES of step 2b: the three W0 readings (M1-OCEAN-SIDE-POURS, M2-SADDLE-SIDES, M3-GROUND-PLATEAUS, first
read at generator 20 before anything moved), G-GRID-VALLEYS-BY-CLASS, G-LAKE-WALK, and the checks above. RED:
G-LAKE-SHARE 4.828 % (§11 item 10); ★ G-GRID-VALLEYS-BY-CLASS (flats 1.470, spilling lakes 1.553) and G-LAKE-WALK
(14.07° against 12°) — both printed NO-BAND until the review fixes, now gates (§11 item 11); the far-swap lake losses (4 501 columns at 14 → 15, 745 at 15 → 16; 3 698 and 558
at generator 20 — they grow with the lakes) and
G-RUNG-HOLD (5 / 2 / 3 columns) as before — step 4's. ★ THE THREE OTHER INSTRUMENTS on generator 21 (the same file,
each against its own generator-20 run after step 2's review fixes): `reference_stand` — its 13 CENSUS lines UNCHANGED;
`shipped_drainage` — the belt's and the plain's lines UNCHANGED, the coast's all moved, because `pick_stands` picks the
coast by the greatest discharge class and step 2b changes that byte's meaning (node 4 718 858 → 5 642 175); `shore_teeth`
— every line moved, because both its stands moved (the coast by the same rule, the largest lake 6 398 → 12 562 nodes),
so its numbers read other ground and compare with nothing at generator 20. The step-4 teeth are still RED on every
stand. ★ CURED BY THE REVIEW FIXES (findings 4 and 9, 2026-09-25): the coast and the plain are PINNED to generator 20's
picks (`drainage_gates::COAST`, `PLAIN`: nodes 4 718 858 and 1 219, each at its node's exact centre) and `shore_teeth`'s
lake stand to generator 20's largest lake's edge (`LAKE_STAND`: face NegX, wet (256, 674), still a lake at generator
21); the rule's own picks print beside them as a reading (the coast rule picks node 5 642 175 today). RE-RUN at
generator 21 on the pinned stands (`step2b_census.txt`, "AFTER THE REVIEW FIXES"), against generator 20 on the same
stands: `shipped_drainage` — EVERY CENSUS line UNCHANGED on all three stands (step 2b moved no dunes number); `shore_teeth`
— the coast's sea lines UNCHANGED at rungs 0–10, at rung 13 the wall 50.62 → 50.87×; the lake near the coast at rung 13
a little; on the lake stand the sea lines UNCHANGED (one disagreeing column more at rung 13) and every LAKE line moved,
because the lake at that edge grew with step 2b (at rung 7 the offset 11.8 → 18.3 km, the reach 11.0 → 16.3 km, the
drawn shore's lean 1.974 → 1.919 against its ground's 1.646 → 1.478; all RED before and after — step 4's).

**THE BLIND SPOTS — CLOSED BY STEP 1 (2026-09-24).** Before step 1 no gate saw the three complaints; `drain_census` at
generator 19 read 0 closed hollows on all three stands (the deepest 0.02 m), on the very ground the owner calls dunes.
What each blind spot was:

- **The dunes.** `drain_census` counts closed hollows at rung 3 (8 m columns) with a 0.1 m floor
  (`bins/examples/drain_census.rs:54`, `:219-225`). At the floor of a 3.125 km ripple 199 m tall, two columns 8 m
  apart differ by 0.026 m (ARITH). So it reads a dune field as drained ground. Its stand is 5.95 km a side (less
  than two ripples), and its "plain" stand is where the roughness is smallest. Its header still says it counts
  minima "on a drainage line", which is stale since W16.
- **The teeth.** No instrument measures the distance from the drawn shore to the ground's own waterline, or the
  wall on it, or the shoreline's direction.
- **The water positions.** No instrument counts the lakes lost at the rung 9 → 10 swap, the inland nodes under the
  sea's level, or a hollow's watershed supply against the budget's supply.

---

## 5. Why the land looks like dunes

- **D1. The noise owns every wave under 32 km, not under 8 km.** `FINE_ABOVE_M` = 4 × 8 192 = 32 768 m
  (`terrain/src/body.rs:94-96`). So the fine octaves run from 25 km down to 49 m. The solved field is a Catmull-Rom
  read of 8 192 m nodes (`terrain/src/artifact.rs:1641-1660`), so it holds no feature narrower than about two nodes
  (16 km). The 25 km octave rides on the solve; the 12.5 km octave and every finer one has NO solve under it. The
  rulings (B2 step 4, W16.1, W16.9 item 5) say "the fine relief under 8 km is noise"; the code makes it 32 km, and
  the comment at `body.rs:86-92` still says 8 224 m and 32 896 m.
- **D2. Nothing drains the noise.** The column kernel reads five words: z, first, slope_share, water, side
  (`recipe/src/plan.rs:138-156`). The discharge row reaches only instruments (`terrain/src/artifact.rs:1433`); the
  receiver byte's shipped readers take only the facies bits (`artifact.rs:515`, `:625`, `:634`). The drawn drainage
  is retired (`terrain/src/river.rs:1-10`). The erosion operators run only in the bench (`recipe/src/amplify.rs:1-6`).
- **D3. The spectrum is a bump with one peak, the shape of a dune field.** The octave slope peaks at the 3.125 km
  octave (`O_PEAK` 7, `SIGMA` 1.4, `body.rs:56-77`). The heights at full roughness: 496, 402, 320, 199, 80, 25, 7.8,
  2.5, 0.9, 0.3 m (sum 1 532 m, `body.rs:66-69`). The ratio between octaves is about 0.8 above 6 km and about 0.3
  under 1.5 km. Natural ground keeps one ratio. So the ground has ONE main hill spacing, 3–6 km, and faces under
  1.5 km are almost smooth.
- **D4. The slope is anchored at the angle of repose.** The fine octaves' RMS slope is `TALUS_RMS × TAN_REPOSE` =
  0.70, about 35° (`body.rs:78-85`) — the slope of a dune's slip face. Where the roughness is one (a macro slope of
  12.5 % or more), the four octaves drawn at rung 7 carry an RMS slope of 0.56 (ARITH).
- **D5. The ridged fold makes closed cells, not networks.** A ridged octave is 1 − 2|n| (`recipe/src/height.rs:443`)
  on isotropic Perlin noise (`terrain/src/noise.rs:101-131`). Its crest is sharp on the noise's zero set and its
  trough is round, so crests close into rings around round pits. River ground is the reverse: soft divides and sharp
  channels that join downhill. The flow stretch promised at `body.rs:128-130` ("8c adds the stretch") was never built.
- **D6. The roughness sets height, never direction.** m = the greater of a 20–120 km placeholder noise (floor 0.06)
  and the solve's slope share (`recipe/src/height.rs:318`). The slope share keeps only the gradient's size
  (`artifact.rs:1765-1783`). On a plain, and on the level flats the deposit leaves at each spill
  (`solve.rs:1018-1049`), m falls back to the placeholder.
- **D7. The ridged LIFT swells the plains.** The ridged term has a mean above zero (`body.rs:132-136`, "THE LIFT"),
  and m multiplies the whole fine sum (`height.rs:325-331`). So on a plain the mean ground rises and falls with the
  placeholder's 20–120 km noise, which the solve never routed. These swells can hold basins the lakes never see.
  Upper bound ~960 m; the real size UNMEASURED.
- **D8. At 100–150 km every feature the eye sees is noise.** Rung 7 draws to 111 km, rung 8 to 222 km, rung 9 to
  445 km (`client/src/ladder_view.rs:13-14`). Rung 7 keeps the 25, 12.5, 6.25 and 3.125 km octaves; rung 8 the
  first three; rung 9 the 25 km smooth octave and the 12.5 km crest (`body.rs:203-232`). From rung 10 no fine octave
  survives and the ground is the solve alone at pyramid level 1. At 100 km a pixel is ~115 m, so the ripples are
  27–217 pixels long (ARITH).
- **D9. The octave lattices nest (medium).** Each wave is exactly half the one before (`body.rs:976-985`); the
  lattice point is direction × radius/λ with no rotation and no offset (`height.rs:163-165`). The crests line up only
  near the coarse corners the sphere passes closely. Its share of the look is UNMEASURED, and it shares the face
  grid's axes, so it may also feed G-GRID (UNMEASURED).
- **D10. The look amplifies it; it is not the cause.** One sand colour for all ground (`client-render/src/terrain.rs:1974`),
  and no cast shadow at 100–150 km (§3, 8s). So only soft light shows the relief. Ruling B1: paint hides nothing.

**MEASURED (step 1, `shipped_drainage`, rung 7, ~206 km squares, generator 19).** The noise makes the dunes; the solve
alone drains:

| reading | belt: shipped | belt: solve only | coast: shipped | coast: solve | plain: shipped | plain: solve |
|---|---|---|---|---|---|---|
| G-HACK n (band 0.45–0.7) | **0.224 RED** | 0.735 RED | **0.205 RED** | 0.725 RED | **0.251 RED** | 0.488 |
| G-HACK c (band 1–6) | 2.63 | 9.89 RED | 2.46 | 8.88 RED | 2.95 | 5.54 |
| closed basins ≥ 10 m deep, per 100 km² | **2.84** | 0.003 | **2.55** | 0.017 | **2.00** | 0 |
| closed basins ≥ 100 m deep, per 100 km² | 0.52 | 0 | 0.51 | 0 | 0.35 | 0 |
| dry ground inside a basin ≥ 1 m deep | **35.6 %** | 3.7 % | **41.3 %** | 9.1 % | 9.8 % | 1.4 % |
| G-BREACH, shipped over solve | 28× | — | 59× | — | 4.3× | — |
| hill spacing | **3.2 km** | 28.4 km | 3.2 km | 22.5 km | 4.2 km | 13.4 km |
| the fine relief's mean (the LIFT, D7) / RMS | +287 m / 330 m | — | +267 m / 315 m | — | +324 m / 423 m | — |

The hill spacing of the shipped ground, 3.2 km, is the spectrum's peak octave (3.125 km, D3); a third of the belt's
dry ground lies in closed hollows; n ≈ 0.2 says water never travels far before a hollow stops it. The solve alone reads
n ≈ 0.73 and c ≈ 9 on the belt and the coast, just over the band: its 8 km network is long and straight (W9).

**Re-read at generator 20 (step 2; `step2_census_gen20.txt`): the dunes did not move, as step 2 never meant them to.**
Shipped G-HACK n 0.226 (belt), 0.207 (coast), 0.252 (plain), all RED; closed basins ≥ 10 m per 100 km² 2.94, 2.37,
2.00; the hill spacing 3.2, 3.3, 4.2 km. The cure is step 3 (R2).

**Example.** Under the belt stand, a solved trunk valley is a round trough at least 16 km wide. On its floor stand
ripples of 25, 12.5, 6.25 and 3.125 km, up to ~500 m tall, all at 35°, with no side valley leading into the trunk.
From 120 km, in one sand colour and with no shadow, that is a dune sea.

---

## 6. Why the shores look like teeth

- **T1. The side is the nearest node's word.** At rungs 0–13 the coast mask's footprint level is zero, so
  `sample_side` reads the ONE nearest fine node (`terrain/src/artifact.rs:1134-1159`, the nearest-node branch at
  `:1148`). One side covers each 8 192-cell square on the face grid (nominal 8 192 m; the face bend changes the size).
  At 120 km one square is ~60 pixels wide (ARITH).
- **T2. The shore law obeys the side, not the ground.** When a host states the side, `shore` ignores the ground's
  own sign and holds the column at least a quarter of |base − water| on the stated side (`recipe/src/height.rs:395-413`,
  `SHORE_SHIFT` 2 at `:336`). So the shoreline is the square's edge, not the place where the ground crosses the
  water, and a wall of about (|g_land| + |g_sea|)/4 stands on it. At rungs 10–13 the base comes from level-1 means
  (16 km nodes), so the band where side and ground disagree can fill a whole square.
- **T3. The shore law allows no coast feature under one node.** No bay, headland, inlet or islet smaller than 8 km
  can exist. So a cure must do BOTH: remove the square side AND give the coast detail under the node. A smooth side
  on today's 8 km data gives a smooth 8 km contour, not a natural coast.
- **T4. The lake's edge has the same fault and one more.** The water level is also the nearest node's word
  (`artifact.rs:1027-1041`). At rungs 0–9 a dry column beside a lake takes the SEA's level (`artifact.rs:1084-1087`),
  so nothing holds it over the lake. A lake column is held under its level by a quarter of how far its ground stands
  over it, so the lake is a flat square pit with a wall on each node line. The doc comment at `artifact.rs:1053-1055`
  says a land column takes "the neighbouring lake's level"; at rungs 0–9 the code never does.
- **T5. At rungs 10–13 the water word comes from pyramid level 1 (16 km).** `fold_water` gives DRY under two wet
  children of four and averages every wet child, sea and lake alike (`artifact.rs:1395-1401`, `:1455-1467`). So a lake
  node alone in its block turns to LAND; a land column in a lake-majority block takes the lake's level and the shore
  law lifts it into a LIP; a block half sea and half lake takes the MEAN of two levels no water has. A second, 16 km
  staircase with lips stands at ~450–700 km. ★ CURED BY STEP 2 (generator 20): the word is the HIGHEST lake level of
  the block's lake nodes, else the sea, else DRY (`artifact::block_water`), and a land column never reads the word —
  it holds the sea, or no water at all where no node of its read stencil is the sea (`column_water`,
  `stencil_holds_sea`). MEASURED: 0 lake columns lost, mixed or shifted at 9 → 10, 0 lip columns.
- **T6. From rung 14 the side is the majority of a 2^(rung−13) block** (`artifact.rs:384-396`). Near one pixel where
  the ladder draws it, but many pixels when the bounded ask pulls a coarse rung near on a fast climb (the W18.5 case).
- **T7. Inland ground under the sea's level is drawn as sea**, with no test of a path to the ocean
  (`terrain/src/solve.rs:1334-1336`; `terrain/src/lakes.rs:186-197`). It shows as square sea-level pools far from any
  coast. ★ CURED BY STEP 2 (generator 20; ruling B7 item 1): the ocean is the largest connected water under the level
  (`land::ocean_mask`), the sea is solved over it alone (`land::sea_level_connected`), and every facies, water word,
  flood seed, load and climate read of the sea reads that ocean (`MacroSolve::ocean`). An inland dry column under the
  sea's level reads `SIDE_INLAND` and the shore law leaves it alone (no mesa); the water sheet and the eye read the
  column's own water, never raised to the sea. MEASURED: CHECK-POCKET-NOT-SEA 0 of 61 393 pocket nodes. ★ AND (review
  finding 1, 2026-09-25) a pocket's dry floor is its own coast-mask word, so it is INLAND at every rung even with the
  sea in its read stencil: G-POCKET-HELD 0 at every rung the census reads (§7).
- **T8. The water and the ground are one colour each** (`client-render/src/terrain.rs:1974`, `:2034`); the beach bit
  reaches no pixel. So the square edge shows at full contrast. LATENT: the beach is also a node square
  (`terrain/src/chunk.rs:404-411`), and it will outline every tooth in sand the day 8e draws colour.
- **T9. D8 may also square the coast above the node scale.** No coastline-direction histogram exists. UNMEASURED.

**MEASURED (step 1, `shore_teeth`, the coast stand and the largest lake, generator 19).**

| rung (square) | the drawn shore's offset from the ground's waterline, median / p90 | the wall on the drawn shore, median / p90 / max | slope's own step | columns on the wrong side | drawn shore's grid lean vs the ground's own |
|---|---|---|---|---|---|
| sea, rung 5 (31 km) | 2.2 km / 8.2 km | 295 m / 495 m / 621 m | 1.8 m | 6.0 % | 2.32 RED vs 1.25 |
| sea, rung 7 (125 km) | **2.9 km / 8.1 km** | **309 m / 674 m / 1 168 m** | 5.0 m | 2.4 % | **1.93 RED** vs 1.42 |
| sea, rung 9 (125 km) | 2.9 km / 7.9 km | 179 m / 1 051 m / 1 532 m | 8.8 m | 2.4 % | 1.78 RED vs 1.60 |
| sea, rung 10 (125 km) | 6.2 km / 21.3 km | 213 m / 1 578 m / 2 064 m | 4.1 m | 5.0 % | 1.46 vs 2.00 |
| lake, rung 7 (120 km) | 3.2 km / 4.1 km | 210 m / 282 m / 425 m | 2.9 m | 2.0 % | 2.03 RED vs 2.03 RED |

**Re-read at generator 20 (step 2):** the coast stand MOVED with the field (`pick_stands` now takes node 4 718 858 on
face NegY, a steep coast), so its numbers read other ground: at rung 7 the drawn shore stands a median 3.6 km (p90
10.9 km) off the ground's waterline with a median 1 396 m wall; the drawn shore's grid lean 2.95 against the ground's
own 2.61. The largest LAKE is now 6 398 nodes: its edge at rung 7 stands a median 3.3 km off its ground's waterline
with a median 261 m wall, lean 1.97. The teeth are step 4's; step 2 did not touch them.

At rung 0 (1 m columns) the coast's node edge carries a **614 m** wall across one column. The drawn shore leans on the
grid while the ground's own waterline in the same square does not: the teeth are the node squares, not the land. The
lake's own waterline leans too, because its level is one word per node (T4). The noise's LIFT (+~290 m, §5) is why the
land column at a square's edge stands so high over the water.

**Example.** A land node stands 50 m over the sea, and its sea neighbour 200 m under it. At the square's edge the
solved ground reads ~75 m under the sea. The land column there is held ~19 m over the water, the sea column ~19 m
under it: a bank runs straight for 8 km, turns 90°, and runs straight again (ARITH from `shore`).

---

## 7. Why the water positions are not believable

- **W1. No river is drawn.** The stamp is retired (`terrain/src/river.rs:1-10`). The width law has no caller outside
  its tests; `river.rs:14-15` and W16.1 say the solve still uses it, and the code says it does not (the sweep cuts by
  stream power with no width, `solve.rs:960-1000`). A river exists only as a dry trough at least ~16 km wide.
- **W2. A lake is whole 8 km squares.** The budget writes one level per basin to each node under it
  (`lakes.rs:300-319`, `:464-487`). The smallest lake is one node, ~67 km² at a face's middle.
- **W3. The budget ignores the watershed — a defect against its own law.** After a hollow closes at its spill, every
  higher node, including the range that drains into it, books its water to the PARENT or to the ocean
  (`lakes.rs:209-259`, `:343-349`, `:354-380`). So a hollow is full only where the rain beats the evaporation over its
  own brim (`lakes.rs:384-390`). Fill-Spill-Merge, which ruling W11 cites, feeds a hollow from its whole watershed.
  The module's own example ("takes a river off the range", `lakes.rs:40-41`) contradicts its code. ★ CURED BY STEP 2
  (generator 20): every node's runoff runs down the ground (`lakes::descent`, Fill–Spill–Merge's flow directions) to
  the leaf whose pit it ends at, or to the ocean. MEASURED: a leaf's watershed supplies a median 11.54 times (p90 74
  times) the runoff of its own nodes.
- **W4. A full hollow's overflow is lost** when its parent holds no water (`lakes.rs:264-281`, `:446-452`): a lake
  spills over its sill and the next basin gets none of it. ★ CURED BY STEP 2: `lakes::cascade` passes the overflow over
  the spill into the sibling (at the leaf its gate descends to), into the parent's own ring, or into the sea.
  MEASURED: 6 839 pours; the books exact (runoff 5 447.10 km³/yr = held 1 607.37 + the ocean 3 839.73 + stranded 0).
- **W5. Too few lakes, and the gate cannot see it.** Every pass's deposit fills the valley and ice hollows up to their
  spill (`solve.rs:997`, `:1003-1040`). Lakes cover 0.07 % of the land against the 0.2–0.8 % ruling W11 names for dry
  interiors. G-LAKE-SHARE is a ceiling (≤ 4 %), so it stays green. The reference's valley lake is the glacial kind this
  fill removes.
- **W6. The small lakes vanish at the rung 9 → 10 swap.** Every lake node that is the only wet node of its level-1
  block turns to LAND at rungs 10–13 (T5), so every lake's outline changes at the swap. That breaks W16's law that a
  rung boundary is invisible. The ring is ~450–700 km since W17 (UNMEASURED); the count UNMEASURED. ★ CURED AT 9 → 10
  BY STEP 2 (`block_water`): 0 of 67 233 lake columns change there. STILL READ at the level swaps (the side there is the
  WET MAJORITY of the footprint, ruling W15): at 14 → 15, 3 698 lake columns turn to land, 211 take another lake's
  level (the largest step 270 m = 0.016 px), 1 319 columns become lake; at 15 → 16, 558, 251 and 448 (MEASURED gen 20).
  Each such column is one cell of the finer rung, which is one pixel at the swap distance.
- **W7. The climate.** P/PET = 0.99 × belt × lift (`climate.rs:776`, `:118`, `:161`). The lift reaches 4 on a windward
  slope, but a hollow's floor usually sits in the lee. At generator 14 only 2 hollows spilled (DOC W11); the count at
  16–19 is not stated.
- **W8. D8 leans on the grid.** One receiver of eight (`solve.rs:784-809`); G-GRID RED at 1.284. For the LAKES the
  strong grid lean is W2 (whole squares), not D8.
- **W9. The 8 km network itself is not dendritic.** On the bench, the bicubic upsample of one belt tile fails Hack's
  law (L = 1.99·a^0.883, n outside 0.45–0.7; DOC survey R1). Four erosion operators at 1 024 m make it pass
  (L = 5.50·a^0.499). This is the measured case for R2.
- **W10. Low weight.** The flexural rebound lifts 16 × 16-node blocks (~131 km, ARITH) by one number each after the
  last sweep (`solve.rs:1098-1124`): a straight scarp, more likely a small dam across a valley. The solve cuts with the
  rain while the budget reads the runoff, and the discharge row is pass 39's rain while the receiver byte comes from
  later routes (`solve.rs:940`, `:1587-1588`, `:1654`, `:1705`). R2 seeds its rivers from that row. UNMEASURED sizes.
  ★ THE BLOCKS' MARK ON THE COAST MEASURED (2026-09-27, `mask_face --edges`, all six faces): 15.25 % of the 120 983
  water/land edges between two nodes lie on a 16-node block line, against 6.25 % by chance, and the dry ground steps
  74.3 m across a block line against 44.4 m inside a block — the steep coast's 130 km staircase on the K0 globes.
  ★ THE DISCHARGE HALF CURED BY STEP 2 (ruling B7 item 2): the shipped row is the Turc–Pike RUNOFF accumulated over the
  receivers of the LAST routing (`MacroSolve::accumulate_runoff`). MEASURED: W10-DISCHARGE-TREE 0 nodes. The passes
  still cut with the rain's drainage (plan question 4). ★ AND SINCE STEP 2b (ruling B8 item 2, amending B7 item 2) THE
  ROW IS THE BUDGET'S OWN WATER over THE WATER'S OWN RECEIVERS (`MacroSolve::follow_the_water`): the runoff accumulated
  down the water's tree, less at each spill what its spilling lake hands the air (the tree's SINKS,
  `MacroSolve::spill_sinks`). MEASURED gen 21: the census's own sum by the same rule differs at 0 nodes; the row into
  the sea is the cascade's `to_ocean` to the unit (3 851 690 606 676 394 mm·m²/yr); every closed body's ends carry what
  it holds. The passes still cut with the rain (question 4, R2's track): the solved heights did not move.
- **W11. THE SHIPPED RECEIVERS LEAVE A SPILLING LAKE UPHILL** (found by step 2's census). The receivers are the routing
  fill's (ruling W11: a scratch surface). The fill raises a whole nested hollow to its OUTER spill, and its flat's
  receivers carry a full inner hollow's river across the parent's DRY ring toward the parent's own outlet — while the
  budget pours that water over the inner saddle into the sibling. Before step 2 no hollow spilled, so the walk never
  went there. MEASURED gen 20: G-RIVER-DESCENT 3 430 rising trunk steps, all inside filled hollows, the worst 4 987 m.
  The discharge row inherits it (plan question 3: A is built). The cure proposed: the shipped receivers follow the
  budget's water (Fill–Spill–Merge's own flow directions: steepest descent on dry ground, across a lake's flat to its
  outlet, over a full lake's spill to the sibling's gate). A change of the receiver byte's meaning: the owner's word
  before step 3, because R2 seeds its rivers from the receivers. ★ CURED BY STEP 2b (generator 21, artifact 9; ruling
  B8 item 2): the shipped receivers are THE WATER'S OWN WAY (`lakes::water_tree`) — dry ground takes the budget's own
  descent; every node of a SPILLING lake's hollow takes the flat step toward the lake's spill (the summed chord to the
  spill says which way, Rho8's split between the two neighbours that bracket the straight line says which neighbour:
  Fairfield & Leymarie 1991, a named scatter under the `FLOW` salt, T9); the spill points at the gate of the side the
  budget pours into; a node under a CLOSED lake's water and a dry hollow's pit ENDS the river. MEASURED: G-RIVER-DESCENT 0
  (3 430 at gen 20). ★ THREE THINGS HAD TO MOVE WITH IT, each MEASURED first at generator 20 by the census's W0 lines:
  1. **The cascade pours by the saddle's STEEPEST OPEN SIDE** (`lakes::open_side`; plan question 2, choice A): the
     binary merge paired the sides by root index, and at a saddle of three sides the overflow went to a side the
     ground did not lead into (M2: 185 saddles of three or four sides; 51 pours, 9.5 km³/yr). ★ AND TOWARD THE SEA IT
     RUNS DOWN THE GROUND (question 1, choice A; Fill–Spill–Merge's own link from an ocean-bound depression to the
     depression its overflow first reaches): the ocean-side gate's descent ended in a lower hollow that met the sea
     earlier for 3 181 of 3 989 pours to the sea (969.3 km³/yr), 613 of them (36.4 km³/yr) in one that was NOT full, so
     no receiver tree could carry the cascade's water (M1). The saddle's sides are sorted with the side the node's
     own water descends into FIRST (off a flat that is the steepest; on a flat every side ties at no drop): MEASURED
     before that order, two closed bodies on a flat divide traded 1.1 km³/yr between the budget and the row.
  2. **A flat is swept from its drains** (`lakes::flats`; question 3, choice A; Barnes, Lehman & Mulla 2014's "toward
     lower ground" in the lattice's own chord; a closed flat is ONE hollow with its pit at its middle): by `(height,
     index)` the sweep opened a leaf of ZERO depth wherever a node of a draining flat was reached before its neighbours
     (M3: 79 721 flats, 716 574 nodes; 8 795 zero-depth leaves holding 462.7 km³/yr; 37 625 of 87 405 descent trunks on
     a flat, their lean 1.486). MEASURED after: 0 zero-depth leaves; the descent trunks on a flat lean 1.213.
  3. **A node at its hollow's spill height costs that hollow nothing (THE BRIM)** — a law the plan did not name,
     found by the stated trough's test: a flat swept from its drains leaves every node of it that drains into a hollow
     at that hollow's spill height, and the budget charged the hollow for covering nodes the full lake never covers (the
     level covers `z < level` only). The budget now charges such a node to the ring above.
  ★ THE COST: the lakes grew. MEASURED by census runs with one change at a time: the water's tree over gen 20's own
  budget keeps G-LAKE-SHARE at 3.510 % but its row into the sea falls 188.2 km³/yr short of the cascade's and 632
  closed bodies hold more than the budget books (ROW-SEA, ROW-HELD RED: B8's "the row's sum into the sea equals the
  cascade's" cannot hold); + the steepest open side and the ground's way to the sea 4.162 %; + the flats 4.741 %; + the
  brim 4.828 %. The largest lake 12 562 nodes (843 022 km²); its edge stands at aim −0.397 −0.825 −0.403 on face NegY (the
  census's own stand line). ★ CORRECTED 2026-09-25: an earlier line put it "in the second-largest inland pocket"; that
  pocket's deepest node stands 43° (about 4 800 km) away and holds a PARTIAL lake only, so the claim was wrong. §11 item 10.

**MEASURED (step 1, `lake_census`, generator 19).**

- **W6 confirmed:** at the rung 9 → 10 swap 529 of 1 287 lake nodes turn to land (30 628 km²); **427 of 506 lakes change
  their drawn water and 345 vanish whole**; 3 753 dry columns on 116 nodes become a LIP over a lake level their ground
  stands under. G-RUNG-LAKE and G-RUNG-LIP RED.
- **W3 confirmed, and sized:** a hollow's watershed supplies a median 12 times (p90 72 times) what the budget gives it.
  Fed from its watershed by the budget's own rule, 2 274 dry hollows turn PARTIAL and 7 687 turn SPILLING; the lakes
  would cover **1.914 %** of the land (today 0.068 %; ceiling 4 %). A floor under the repair: W4's lost overflow stays.
- **Where the rivers end:** of 37 966 river heads (drainage ≥ ~6 700 km²), 21 130 end in a dry closed basin, 13 217 in
  the ocean, 2 611 in an inland pocket, 1 008 in a closed lake. Every river ends and no trunk rises (G-RIVER GREEN).
- **T7 / W7 far larger than read:** 148 inland pockets, 59 470 nodes, **3.2 million km²**, stand at or under the sea's
  level with no path to the ocean; the largest is 1.35 million km² and 11.8 km deep, the second 0.70 million km² and
  9.2 km deep. The client draws every one at the sea's own level. The owner's question §11 item 3.
- **W10 confirmed:** the shipped discharge row disagrees with the discharge re-accumulated over the shipped receivers
  at 1 304 002 nodes (RED).

**MEASURED (step 2, `lake_census`, generator 20; `step2_census_gen20.txt`).**

- **The lakes:** 67 233 lake nodes, 3.883 × 10⁶ km², 2.19 × 10⁵ km³; 3.51 % of the land; 3 883 patches, the largest
  6 398 nodes (429 363 km²). The bodies DRY 9 599, PARTIAL 1 549, SPILLING 5 839; the leaves DRY 9 720, PARTIAL 2 532,
  SPILLING 7 036 of 19 288. The plan's floor from the step-1 what-if was 1.914 %; the cascade added the rest.
- **The pockets:** 236 pockets, 61 393 nodes, 3.30 million km², 1.52 × 10⁷ km³ under the sea's level; by the budget
  DRY 181, PARTIAL 45, SPILLING 10. The largest (28 913 nodes, 1.57 million km², 11 867 m deep) is DRY. The FIRST land
  held 3 pockets of 17 799 nodes (plan question 9). The flood raises them and the deposit fills them only a little:
  the routing's pit volume at the last route is 8.73 × 10⁹ steps (1.27 × 10⁹ at gen 19).
- **The sea:** 3 591 m (3 566 m at gen 19, +25 m; the plan's ARITH ≤ ~24 m); the ocean share 78.11 % (78.59 %). The
  lakes' fixed point: 1 re-solve, then still; no connected solve re-seeded.
- **The rung swaps:** as W6 above; G-RUNG-HOLD (plan risk R7) RED: 19 dry columns at 9 → 10 whose INLAND/LAND word
  changes while their ground stands under the sea — the largest surface step 6 090 m = 11.9 px at the swap distance;
  5 at 14 → 15 (0.32 px), 1 at 15 → 16. ★ After the review fixes: 5 at 9 → 10 (731 m = 1.43 px), 2 at 14 → 15, 3 at
  15 → 16 (below).
- **The rivers:** as §4 G-RIVER; the pocket ends are 0 by construction (2 611 at gen 19).
- **The cost:** the solve 140.6–143.0 s in the census (140.6–151.6 s over six runs; 114.2 s in the gen-19 census: about
  +25 %, the plan's ARITH +15–20 %); the hierarchy, the descent, the budget and the cascade 0.3 s.

**MEASURED (step 2's review fixes, `lake_census`, generator 20, 2026-09-25; the lines in `step2_census_gen20.txt`).**

- **A pocket's floor is never lifted (review finding 1):** the floor under a pocket read LAND, and where the sea stood in
  its read stencil (whose reach doubles with the pyramid level) the shore law lifted it a quarter of its depth over the
  sea. Now a dry node whose row stands under the sea's level is the coast mask's word 2 (`artifact::Side::Pocket`,
  counted in `CoastCounts`), and it reads INLAND at every rung. G-POCKET-HELD 0 of 60 383 pocket columns at rungs 9,
  10 and 13; 0 of 15 657, 3 853 and 944 at 14, 15 and 16. A far cell whose footprint holds a pocket's floor as a
  minority reads LAND by W15, and the law holds 1 of 953 such cells at rung 14, 1 of 801 at 15 and 2 of 457 at 16
  (the deepest 1 413 m under the sea). G-RUNG-HOLD: 5 columns at 9 → 10 (731 m = 1.43 px; was 19 and 6 090 m), 2 at
  14 → 15 (was 5), 3 at 15 → 16 (0.106 px; was 1). What stands is a LAND rim column beside both a pocket and the sea.
- **The row against the budget (review finding 3, plan question 3):** the row delivers 5 447.1 km³/yr from the land
  to the sea, the cascade 3 839.7 km³/yr: the row carries to the sea the 1 607.4 km³/yr the budget holds in its
  hollows. Of the 5 322 hollows that spill into the sea and are not full, 4 544 have a row leaving them; the largest
  row out of one is 1 044.8 km³/yr (ROW-OUT-OF-CLOSED-HOLLOWS). The cure is B (the budget's own water) or the
  receivers of W11: the owner's word.
- **The cascade's walk (review finding 6):** 28 098 rings visited over 19 288 leaves, with the skip over full rings.
- **The sea:** the lakes' fixed point 1 re-solve, converged; no connected solve re-seeded, none unsettled (review
  finding 4). The artifact's digest moved (the mask's word 2); the sea, the ocean share, the golden fields and the
  identity did not.
- **The land (review finding 10):** every line of the census now divides by every node that is not the ocean: the
  lakes' share by area 3.510 % (the line that divided by `z > sea` read 3.62 %); by node count 3.40 %, labelled.

**MEASURED (step 2b, `lake_census`, generator 21, artifact 9, 2026-09-25; `step2b_census.txt`).**

- **The tree:** 1 880 042 dry nodes take the budget's descent (0 do not); 47 162 nodes of 2 319 spilling lakes' hollows
  cross to 2 315 spills (steps: 38 465 split, 7 428 straight, 1 269 nearest); 49 336 closed-lake ends; 0 rings, 0
  disagreeing exits, 0 short sinks.
- **The row:** W10-DISCHARGE-TREE 0; ROW-SEA 3 851.69 = 3 851.69 km³/yr; 0 of 2 571 closed hollows that meet the sea
  leak (4 544 of 5 322 at gen 20); ROW-HELD 0 of 6 408.
- **The rivers:** G-RIVER-DESCENT 0 (3 430); 6 101 heads — the ocean 3 745, a closed lake 1 442, a dry basin 914; the
  ground rises under a lake's flat surface on 3 335 trunk steps, the floor on none.
- **The budget:** the hierarchy 17 623 depressions (29 265), 10 694 leaves (19 288); the bodies DRY 5 127, PARTIAL
  1 281, SPILLING 2 319; 5 401 pours into another hollow's side, 1 909 into the ocean's side that the ground leads into a
  lower hollow, 144 off saddles of three sides or more; the books 5 449.00 = 1 597.31 + 3 851.69 + 0 km³/yr.
- **The lakes:** 93 225 lake nodes (67 233), 5.342 × 10⁶ km², 3.14 × 10⁵ km³; G-LAKE-SHARE **4.828 %** RED (3.510 %).
- **The sea:** 3 591 m and the ocean share 7 811 / 10 000, both unchanged in the pinned words; the lakes' fixed point
  moved the level FOUR SIXTEENTHS DOWN (MEASURED by the review, 2026-09-25: from the same 57 462 sixteenths before the
  lakes, 57 453 at gen 20 and 57 449 at gen 21 — a quarter of a metre; the lakes hold 3.14 × 10⁵ km³, 2.19 × 10⁵ at gen
  20; 2 pocket nodes of 61 393 changed side), and the climate over it moved its classes on some thousands of rows (`artifact_diff`: temperature 3 068, rain
  5 113, aridity 28 131).
- **What moved in the artifact** (`artifact_diff` against the gen-20 artifact): the solve's heights 0 of 8 871 936, the
  rows' heights 0, the province 0, the pyramid's heights 0, the sea's metre 0; the lake levels 77 697 nodes, the rows'
  water 76 008, the facies 30 574, the pyramid's water 35 116 words, the coast mask 11 192 bytes; and the two meanings,
  the receiver slot 427 513 rows and the discharge class 492 787 rows.
- **The flat walk across a spilling lake** (`G-LAKE-WALK`, the planet's own T9, 37 303 six-step walks): mean error
  14.07°, p90 23.37°, exact lattice runs 21.3 %; the rule before the split from the same starts 20.06°, 34.99°, 57.4 %.
  The walks' axes lean 1.605 against the control's 1.808 and the straight lines' own 1.425 (the lakes are node squares).
  ★ RED against test T9's 12° bound since the review fixes (it was printed NO-BAND after it failed on the planet: a gate
  is never turned into a reading after it fails); the owner's word on a bound for node-square lakes is owed (§11 item 11).
- **The flat law by the water's class** (`G-GRID-VALLEYS-BY-CLASS`, the area rule's 97 157 trunks by the class of their
  start): dry ground off the flats 51 570 trunks, 1.414 (they lean to the diagonals: 45° 14 317, 135° 18 224); on a flat
  of the ground 34 699 trunks, 1.470 (they lean to the ROWS: 0° 9 462, 90° 12 753 — read in the code, each flat node
  heads for its ONE nearest drain (`lakes::flats`), and where a flat's drain edge is a lattice row that line is a
  lattice axis; how much of the lean that explains is UNMEASURED); across a spilling lake
  10 888 trunks, 1.553. ★ RED since the review fixes on the flats and the lakes (it stated the band ~1.006 and printed
  NO-BAND before).
- **The cost:** the solve 152–171 s over five runs (141–152 s at gen 20); the hierarchy, the flats, the budget and the
  tree inside it.

**Example.** A hollow lies at the foot of the belt's wet range, and the range drains into it by the solve's own
receivers. The budget counts only the rain under the hollow's brim, so the hollow is a dry pan. A pond stands
instead where a hollow's own floor is wet; from 150 km the pilot sees it as a square, and past ~450 km not at all.

---

## 8. THE PLAN (agreed in general by the owner, ruling B6, 2026-09-24)

Each step ends with the census numbers, the three stands' pictures, and the REFERENCE STAND's picture beside the
reference (§9). State legend: ⬜ not started · 🟨 in progress · ✅ done (with the commit).

★ **THE ORDER SINCE RULING B13 (2026-09-26): 1 → 2 → 2b → 4 slice 0 (the bench) → the washboard MEASURED and PARKED (§8d) → 4 slice 0 round 2 (N2, §8e: DONE, N2 is the shore, the 30 m band kept, the filled troughs accepted until R2/R4) → 4 BUILT (N2 as the integer shore law on both hosts, re-measured by the bench) → the flight of ALL stands against BOTH references → 3 (R2: decides which water drives the cut, measures D∞) → the basins again → 6 → 7; slice 0b (narrow water at the far swaps, SL6) when the owner asks.** (Rulings B8–B12 set the earlier orders.)
other file uses ("step 3" is R2, "step 4" the shoreline); only the order changed. Step 2's pictures showed every small
lake as an 8 km square, so the edge law (step 4) now comes BEFORE R2 on today's ground, and the rivers follow the
water (step 2b) before either, because R2 seeds its rivers from them. R2 starts with slice 0 (the bench and a
hillshade for the owner's look) before any bake service.

| # | step | cures | state |
|---|---|---|---|
| 1 | **Measure first, no world change.** The "before" pictures (the three stands + the reference stand). New census lines that can go red: G-HACK and G-BREACH on the SHIPPED ground at rung 7 over ~200 km (the dunes number); a teeth number (the drawn shore's distance to the ground's waterline, the wall height, the shoreline's direction); G-HYPSO and G-RIVER on the final field; the lakes lost at 9 → 10; the inland nodes under the sea's level; the watershed supply against the budget's. The skyline numbers on the reference stand (11_reference_trace's rule). One job at a time: only while the `perf` tree is idle (2026-09-24: it is testing; the instruments are written meanwhile, no build in this tree). | makes each complaint a number | ✅ NUMBERS (generator 19, `step1_census_gen19.txt`) and the "before" PICTURES (`pictures/*_before.png`, §8b), 2026-09-24, committed |
| 2 | **Repair the lake budget.** Feed each hollow from its whole watershed; pass a full hollow's overflow on; re-accumulate the discharge after the final route; keep a small lake's level at pyramid level 1 (no lake lost at 9 → 10). New GENERATOR_VERSION and pins. Goes BEFORE R2, because R2 seeds its rivers from the discharge row. ★ AND (ruling B7) the inland pocket is a closed basin and the sea stands over the connected ocean. | water positions (part), W6's rung seam | ✅ BUILT and MEASURED 2026-09-25 (generator 20, artifact 8, `step2_census_gen20.txt`), pins re-recorded; the PICTURES taken (`pictures/*_step2.png`, §8b: the lakes are there, each one an 8 km square); committed on branch `game` 2026-09-25 (ruling B8 item 4) |
| 2b | **The rivers follow the water** (ruling B8 item 2; plan question 3 choice B; amends B7 item 2). The shipped receivers and the discharge row follow the budget's own water: a full hollow's river runs over its spill into the sibling (Fill–Spill–Merge's flow directions), and a closed body that never fills passes nothing on. New GENERATOR_VERSION and pins. | G-RIVER-DESCENT (3 430 rising steps at generator 20); the row's 1 607 km³/yr out of held hollows | ✅ BUILT, MEASURED and COMMITTED 2026-09-25 (generator 21, artifact 9, `step2b_census.txt`, `step2b_lake_depths.txt`; pins re-recorded; §7 W10, W11; pictures `pictures/*_step2b.png`, §8b): G-RIVER-DESCENT 0, the row the cascade's to the unit, 0 closed hollows leak. Committed with two REDs by ruling B9: G-LAKE-SHARE 4.828 % (judged after step 4) and the flat law (G-GRID-VALLEYS-BY-CLASS flats 1.470 / spilling lakes 1.553, G-LAKE-WALK 14.07°; cured as step 2c) |
| 2c | **The flat directions stop leaning on the lattice** (ruling B9 item 2): across a filled flat and a spilling lake the water's direction reads Barnes, Lehman & Mulla's two combined fields (or a target that does not collapse onto one nearest drain), measured one change at a time against V3 and generator 21; G-LAKE-SHARE read again with it. | G-GRID-VALLEYS-BY-CLASS, G-LAKE-WALK | ⬜ BEFORE step 3 (R2 must not carve along a grid diagonal) |
| 3 | **R2: one eroded level at 1 024 m in the artifact**, with the two operators the bench lacked (the height retargeting that holds the macro heights, the multi-scale breach); then R4's second half: the noise only BELOW the solved level. Cost (survey): ~17 core-hours once for the home planet, 512 KB a tile against 40 KB, an artifact version, a lattice over `MACRO_EDGE_CEILING` 2 048. Calibration: Earth, through Hack's law (T9). | the dunes at 100–150 km; valleys that join | 🟨 DESIGNED (`r2_design.md`, 2026-09-24) with 23 skeptic findings OPEN (§16 of it: 6 HIGH); slice 0, the bench with the owner's look, comes before any service (ruling B8 item 3); AFTER step 4 since B8 |
| 4 | **One shoreline from one field, on today's ground** (ruling B8 item 1 moved it BEFORE R2; it was "on the R2 ground"). The sea's shore and the lake's edge from where the ground crosses the water's level, not from a node square; the lake's level held by its dry neighbours (W6's owed law); plan question 5 (the dry-land hold) and the far-swap lake losses decided here. The law does not depend on which ground it reads: R2 later gives it the 1 km bays and headlands (T3), and the pictures are judged again then; until R2 a shore may look dune-shaped (stated and accepted, B8). | the teeth (sea and lake); step 2's square lakes | 🟨 SLICE 0 BUILT AND RUN (the shoreline BENCH, §8c, 2026-09-25; no world change): the smooth rule N1 is steady at rungs 0–9 (the shore moves p99 ≤ 1.4 px, walls on 0–2 % of the shore against today's 84–97 %); the rough rule O1 jumps 3–9 px at almost every swap (a W16 breach); EVERY rule, today's too, jumps 8–9 px at the far swaps 9→10 and 10→11 (the bench's second slice, 0b); the lakes and valleys themselves follow the lattice (the washboard, §8c). ★ ROUND N2 RUN (§8e, 2026-09-26, NOT committed): N1's side + a fade per octave + a 30 m band + the side hold — the DECIDING NUMBER PASSES (1.40 px / p99 0.35 px), the texture stays to the water, no wall at rung 7 on three of four stands, 7 columns whose drawn water disagrees with the side against N1's 768; its prices: the long waves' troughs filled near the water (p99 81–97 m), and the band moves a steep coast out over deep water (p99 935 m); RED: narrow water at the far swaps (0b), a rounded bump per node on a steep coast; the owner's word asked on the band and on building N2 |
| 5 | **G-GRID again on the R2 field.** The D8 decision (MFD with a weight, or a hexagonal mesh = a new world, SL5) only if still red. | water positions (grid lean) | ⬜ |
| 6 | **Lakes with outlets and river mouths** (the spill carve, a delta); **R3**: the 1–5 km valleys under the shipped level, derived per fixed patch on both hosts, the card as the builder (a CPU core takes ~330 ns a cell an iteration, DOC R1). | the reference's valley scale | ⬜ |
| 7 | **G-LOOK.** The owner's word on the three stands and the reference stand. Only then 8e starts (B1). | closes B1 | ⬜ |

**After the arc — THE DRESSING, registered so it is not forgotten** (`docs/design/DEFERRED.md` D-TERRAIN-8): the snow
on the tops (8e reads the ice bit), the ground's colour and the beach (8e), the forest as a mass (8e + the V4 art
assets + the canopy fold), the cliffs, mesas and bedded rock faces (8f), the long far shadows (8s, the `perf` tree — wanted, but not needed to judge the pictures, B6.5 amended),
the water's look (8o), the clouds (the weather plan).

### 8a. Step 1's instruments (written 2026-09-24 by workflow `wf_68fd94d6-341`; built, linted and RUN the same day)

| instrument | what it reads | the lines that can go RED |
|---|---|---|
| `lake_census` (extended) | G-HYPSO on the final field; G-RIVER; the inland sea; the discharge tree against the final receivers (W10); the lakes and the lips at the rung 9 → 10 swap; the watershed what-if (W3) | G-HYPSO-HUMPS, G-HYPSO-AGE, G-RIVER-END, G-RIVER-DESCENT, W10-DISCHARGE-TREE, G-RUNG-LAKE, G-RUNG-LIP, CHECK-* |
| `shipped_drainage` (new) | THE DUNES NUMBER: the shipped ground at rung 7 over ~206 km on the belt, the coast, the plain (or a stated direction), shipped / solve only / their difference: G-HACK, G-BREACH, the spill-depth census, the fine relief's mean, RMS, slope and hill spacing | G-HACK-c, G-HACK-n, SHIPPED-PATH-DIFFER, SPILL-SPLIT |
| `shore_teeth` (new) | THE TEETH NUMBER at rungs 0, 5, 7, 9, 10, 13, for the sea and a lake: the offset of the drawn shore from the ground's waterline, the wall, the grid lean of the drawn shore against the ground's own waterline, the columns on the wrong side | G-TEETH-OFFSET, G-TEETH-GRID, G-TEETH-GRID-GROUND, G-TEETH-SELFCHECK, G-TEETH-BASECHECK |
| `reference_stand` (new) | THE REFERENCE STAND: the pose by a stated rule, the commands for the picture tools, the skyline beside the reference's numbers, the relief 30–60 km | G-REF-DETAIL-TO-HORIZON, G-REF-SHIPPED-PATH, G-REF-SUN-* (the skyline lines are a REPORT by ruling T6 ask 5, never a gate) |

Shared code moved into `crates/bins/src`: `drainage_gates.rs` (G-HACK, G-BREACH and the routing out of `erosion_bench`;
`pick_stands` and `cell_of` out of `drain_census`), `shore_geometry.rs` (`RungReader`, a mirror of the chunk builder's
crate-private column read through public functions; every instrument checks it against `vd_terrain::chunk::column_field`),
`skyline.rs` (the march and the break rule out of `skyline_march`).

**DONE 2026-09-24 (on `af21326`, the `perf` tree merged into main):** `cargo fmt -p vd-bins`; the release build of
`vd-bins` and its examples with no error and no warning; `cargo clippy -p vd-bins --examples --lib -- -D warnings` clean;
the three new modules' unit tests pass (3 of 3). ★ THE THREE MOVES CHANGED NOTHING, MEASURED: the old sources from
`af21326` were built beside the new ones and run with the same arguments — `skyline_march` byte for byte, `drain_census`
and `erosion_bench` (`--iters 20 --fine-span 512 --fine-iters 1 --halo-iters 8`) equal on every line but the timings.
The four instruments then ran one at a time (15:25–15:43); their lines are in `step1_census_gen19.txt`. Every
instrument's self-check read GREEN (SHIPPED-PATH-DIFFER 0, CHECK-RUNG-SWAP 0, CHECK-WHATIF 0, G-TEETH-SELFCHECK all,
G-REF-SHIPPED-PATH 0, SPILL-SPLIT 0), so the numbers are the shipped path's.

**CHANGED BY STEP 2 (2026-09-25):** `lake_census`'s watershed WHAT-IF is gone — the budget itself is the watershed
now, so the replica (`budget_rule`, `fill_level`, `deficit_rate`, CHECK-WHATIF) is deleted and the budget's own lines
print instead (CHECK-BUDGET-STALE, CHECK-BUDGET-CONSERVE, G-LAKE-SHARE, BUDGET-LEAVES). `terrain_descent` is deleted
(the census reads `lakes::Descent`). The inland-sea block is an independent CHECK of the solve's ocean (CHECK-OCEAN,
CHECK-POCKET-NOT-SEA). The rung-swap block reads three swaps and splits G-RUNG-LAKE into LOST, MIXED and SHIFTED, with
G-RUNG-HOLD beside them. The river set is read by the drainage area and, for comparison, by the step-1 rule.

**Read with care.** `G-HACK-n` can read GREEN on a dune field (radial flow into round troughs gives n ≈ 0.5); only
`G-HACK-c` under 1 separates it, so read both. The spill-depth, breach and hill-spacing lines have no published band in
our units: they are READINGS that step 3 (R2) must move, not gates. `G-TEETH-GRID` treats a shoreline's windows as
independent, so read it against `G-TEETH-GRID-GROUND`, the ground's own waterline in the same square.

### 8b. The "before" pictures (2026-09-24, generator 19, headless pilot capture, captioned "no far shadow")

One cluster boot on slot 37, the pilot camera at each stand, a picture only after the home planet's artifact was HELD
and the home ladder had nothing pending and nothing urgent (a far planet's six rung-18 chunks stay urgent while its
artifact is on the wire — the known far-body pop-in; the settle rule excludes rungs above the home ladder's own).
The sun cannot be stated: it follows the cluster's clock and reads the same at every fresh boot (the star at
`-0.0297 -0.9993 -0.0241` in the planet's frame).

| picture | the stand | the sun | what it shows |
|---|---|---|---|
| `pictures/reference_before.png` | the reference stand (§9), eye 400 m over the solved ground | 24.8° up, 141.7° off the nose | a flat tan plain to a flat horizon, faint ripples, no ridge against the sky (the skyline's 1.2° range) |
| `pictures/belt_before.png` | 150 km over the belt aim, nose inland, 20° down | 25.7° up | THE DUNES: ripples a few kilometres apart over the whole frame, no valley; the far-left coast a staircase |
| `pictures/coast300_before.png` | 150 km over a point 300 km inland of the coast stand, nose toward the sea | 65.7° up | THE TEETH: the shoreline a staircase of straight runs and 90° steps along the grid |
| `pictures/plain_before.png` | 150 km over the plain aim, nose inland | 35.0° up | THE DUNES again, the same spacing; a strip of sea on the upper-left horizon |

Refused and not kept: a first reference picture taken before the artifact landed (the recipe's own relief drawn),
and a coast picture from the coast node itself (the frame held only the sea: the shore stood under the camera).
The red ball is the ruler (slice 8p). The HUD's "over the recipe" and the finest rung 3 at the reference stand are
the CLIENT DEFECT of §3a, cured the same day.

**AFTER STEP 2 (2026-09-25, generator 20, artifact 8, NOT committed; the same poses, the same settle rule, one cluster
boot for the four stands and a second boot for the pocket stand, because one slot holds four clients; "no far
shadow").** The poses are the "before" poses, so the pictures compare the same place. The sun is the same.

| picture | the stand | what it shows, against the "before" picture |
|---|---|---|
| `pictures/reference_step2.png` | the reference stand | the same flat tan plain to a flat horizon; the eye now 779 m over the drawn ground (402 m before: the field under the pose moved, the pose did not) |
| `pictures/belt_step2.png` | the belt | the same dunes; ★ NEW: about fifteen small lakes, EACH ONE A FLAT BLUE SQUARE, one node (8 km) wide, on the dune ground — the node-square edge of T4, which step 2 made visible by making the lakes exist |
| `pictures/coast300_step2.png` | 300 km inland of the coast stand | the same staircase coast (step 4's work); a few small square lakes near the shore |
| `pictures/plain_step2.png` | the plain | the same dunes; ★ NEW: about forty square lakes, a chain of them along one grid line, and larger rectangles on the right horizon — the squares are the strongest new feature in the frame |
| `pictures/pocket_step2.png` | NEW STAND: 150 km over the deepest node of the largest pocket (1.57 million km², 11.9 km under the sea's level, DRY by its budget), nose across the sun (the pose from the census's aim, `scratchpad/pocket_pose.py`, the stand tool's own framing rule) | a dry tan basin floor with a few crater rings, NO sea; at generator 19 the client drew this ground as ocean at the sea's level (59 470 pocket nodes carried the sea's bit) |

**READ.** Step 2 did what it was for: the water budget is right in amount (3.51 % of the land) and no pocket is sea.
The dunes and the sea's teeth did not move, as planned. But the new lakes are drawn as 8 km squares, so on the belt
and the plain the pictures now show a NEW visible fault: blue tiles on the dunes. The cure is step 4's law (the lake's
edge where the ground crosses the lake's level, T4); the plan's order puts step 4 after R2. The owner's word is asked
on that order.


**AFTER STEP 2b (2026-09-25, generator 21, artifact 9, NOT committed; the same poses and settle rule; boot 1 the four
stands, boot 2 the pocket and a stand over the second pocket's deepest node, boot 3 a stand looking straight down from
1 000 km over the largest lake; "no far shadow").**

| picture | the stand | what it shows |
|---|---|---|
| `pictures/reference_step2b.png`, `belt_step2b.png`, `coast300_step2b.png`, `plain_step2b.png` | the four "before" poses | the same as step 2 (the heights did not move, MEASURED by `artifact_diff`): the dunes, the staircase coast, the square lakes; on the plain one lake is now a longer rectangle |
| `pictures/pocket_step2b.png` | the largest pocket | unchanged: a dry basin floor with crater rings |
| `pictures/basin2_step2b.png` | NEW: 150 km over the deepest node of the second pocket (642 554 km², 8.2 km under the sea's level, PARTIAL) | ★ A FLOOR NOBODY SAW BEFORE STEP 2 (it was drawn as sea at generator 19): ROWS OF REGULAR ROUND BUMPS in lines, like an egg carton, long straight water strips along grid lines, square lakes, and a tall straight wall at the lower right. Cause UNMEASURED |
| `pictures/highlake_nadir_step2b.png` | NEW: 1 000 km straight over the largest lake's edge node (12 562 nodes, level 5 983 m, 2.4 km over the sea) | ★ NOT ONE WATER SURFACE: blue and tan stripes with staircase and dotted diagonal edges. The probe: 84 % of the frame is rung 11 ground (2 048 m cells); the blue is the sheet over that ground where the ground stands under the level, and over the deep floors the sheet hides (not drawn) |

**MEASURED BESIDE THE PICTURES (`artifact_diff depth`, `step2b_lake_depths.txt`).** The lakes are shallow on the
whole: by area 35.7 % of the lake stands under 10 m of water at generator 21 (39.7 % at generator 20), the area median
depth 19 m (17 m). ★ The largest lake is NOT a thin sheet: its median depth is 75 m and 2.2 % of its nodes stand under
10 m. So the first reading of the nadir picture ("a level that stands on a flat") is REFUTED for that lake; the stripes
come from the far rungs' drawing (rung 11 reads the pyramid's block means under the block's highest lake word), and
their cause is UNMEASURED — owed to the shoreline bench's far-rung lines (CHECK-DRAWN-IS-SIDE and G-SEA-OVER-DRY at
rungs 10–13), with this lake and the second pocket added to the bench's stands.
---

### 8c. THE SHORELINE BENCH — plan step 4, slice 0 (2026-09-25, generator 21; built, run, NOT committed)

`cargo run --release -p vd-bins --example shoreline_bench -- --census docs/investigation/2026-09-25/shoreline_bench_census.txt
--panels docs/investigation/2026-09-25/shoreline_bench` (383 s with a fresh solve; 3.6 GB peak). An INSTRUMENT: no file under
`crates/terrain`, `crates/recipe`, `crates/seed`, `crates/wire` or `crates/client` changed (`git diff --stat` empty). For each
candidate rule it computes the DRAWN set — the drawn ground `s` and the drawn water `l` per column, wet by the sheet's own rule
`s < l` — at rungs 0–13 on eight stands (the belt, the coast, the plain, the reference stand, the largest pocket, a GENTLE coast
of slope 1/96, the second pocket's floor, the high lake), and paints 50 panels (a top-down hillshade with the drawn water, and an
oblique view; four tiles each: R0 today | C0 the pure contour / N1 | O1). Built by workflow `wf_b30fd2c2-c03` (its build agent was
stopped by the stall watch while it waited on a run; the code, 7 800 lines, was finished and checked in the main session).

**THE INSTRUMENT IS TRUE (self-checks, all GREEN):** CHECK-R0 176 of 176 (today's rule equals the shipped column read,
`vd_terrain::chunk::column_field`, bit for bit), CHECK-R0-F64 176, CHECK-SHEET-COLUMNS 72 of 72 (the column-drawn set equals
the sheet's own vertices), CHECK-CACHE-FIELD 176; the controls read a line 1.000, a Koch curve 1.27 against 1.262, fractional
surfaces at H 0.3/0.5/0.7 inside their bands. One stated weakness: CHECK-D-STAIR.KINK is RED — the kink gate cannot see an 8 km
staircase in a 31-node window, so the grid lean (G-SHORE-LATTICE) carries the staircase instead.

**THE DECIDING NUMBER (survey §6.4), the gentle coast, the shore's sideways step at a swap (band: p99 ≤ 1 px, max ≤ 2 px):**

| rule | swaps 0→1 … 8→9 | 9→10 | 10→11 | reading |
|---|---|---|---|---|
| R0 today | p99 1.35–2.27 px, max 2.5–4.1 px | max 2.5 px | **8.4 px** | the node square is steady, its wall is not |
| N1 the node-scale side, one field | **p50 0.00 px, p99 0.58–1.40 px, max 1.0–2.5 px** | **8.9 px** | **8.5 px** | steady until the pyramid; the far rungs fail |
| O1 the ground's crossing, a coarser cell from the line | p99 1.9–6.6 px, **max 3.3–8.9 px at nearly every swap** | 8.9 px | 8.6 px | a W16 breach at every rung |
| C0 the pure contour (control) | max 3.5–8.9 px | 8.8 px | 2.5 px | W6's measured shore creep, as predicted |

By the survey's rule O1 FAILS (its step is not bounded where its clamp binds: 95.5 % of the pairs at rung 7, walls on 416 of
7 358), so **N1 stays until R2**; and **no rule is steady at 9 → 10 and 10 → 11** — the far rungs read the pyramid, and their
cure (the far fold, V's crossing byte, the SL6 sizes) is the bench's second slice (0b).

**THE WALLS AT THE SHORE, rung 7 (a step across the drawn shore over 1 ‰ of the ground's own neighbour step):** R0 today walls
84–97 % of the shore pairs (the teeth; up to 36 × the ground's step on the coast); **N1: 0 of 688 (belt), 0 of 2 943 (coast), 32
of 5 572 (plain, 0.6 %), 92 of 4 518 (gentle, 2.0 %), the worst 3.3 ×**; O1: 5–16 %, the worst 14.5 ×. N1's remaining walls stand
where a mirrored node enters the read (v2's finding 1): G-SIDE-VS-GROUND reads p99 0 m on the plain but up to 72–104 m at a few pairs.

**THE LAKES' SHAPE, pooled over the stands at rung 7 (Earth's lakes 1.12–1.40):** R0 1.25 on 38 lakes (squares joined into
staircases read rough), C0 1.19 on 173, **N1 1.04 on 36 (too smooth: round ponds)**, O1 1.12 on 143. On the plain N1 passes every
drawn-set line (no water over dry ground, no lake that appears or flickers); on the gentle coast it fails a few at rungs 7–12.

**THE HIGH LAKE'S STRIPES, MEASURED (DEFERRED "A HIGH LAKE SEEN FROM 1 000 km …"):** (1) at rungs 7–9, 130 979 / 32 476 / 7 722
columns of the lake draw as LAND under today's rule: the drawn ground stands EXACTLY on the lake's level (the shore law holds a
column with no depth at its level, and the sheet draws only `s < l`) — N1 and O1 read 0 there; (2) at rungs 10–12 no column inside
the lake draws dry, but the sheet stands over 7 111 / 2 346 / 283 side-dry columns beside it; (3) ★ THE PANELS SHOW THE MAIN CAUSE
IN THE GROUND ITSELF: parallel ridges at exactly 45° cross the lake and the second pocket's floor, one node apart, with regular bumps
along each crest — the WASHBOARD of D8 routing on a smooth slope (Fairfield & Leymarie 1991: *"the derived water channels tend to
flow in parallel lines along preferred directions engendered by the sampling grid orientation"*; `lakes_and_landscape_models.md`
§3.4; DEFERRED "THE GRID STILL SHOWS IN THE VALLEYS"). No shore rule cures it; R2 would carve its 1 km valleys along it.

**WHAT THE PANELS SHOW THAT THE LINES DO NOT (read in the main session, all eight stands at rung 7, the gentle coast and the
plain at rung 3, two oblique views):**
- ★ **N1 FLATTENS THE GROUND AROUND EVERY LAKE AT CLOSE RANGE** (`gentle_r03_top_…`, `plain_r03_top_…`): at rung 3 (32 m
  cells, a pilot landing on a shore) each N1 lake stands in a wide disc of smooth, textureless ground that ends at STRAIGHT
  edges on the node lines — v2's findings 19 and 23 (the fade takes the whole fine relief; its reach is node-aligned). No line
  of slice 0 reads it (FINE-RMS-NEAR-SHORE and the halo's edge are owed readings).
- ★ **N1 KEEPS A SCALLOPED STAIRCASE ON A STEEP COAST** (`coast_r07_top_…`): where the rows jump kilometres between a shelf
  node and a deep-sea node, the smoothed field still crosses the water on the node staircase, with a regular notch at every
  node along the diagonal coast. A candidate cure for the bench's next round: CLAMP the node words to a band around the water
  before the read, so the side, not the depth, decides the line (a diagonal staircase of pure sides reads a straight line).
- **O1** keeps the texture but draws thin dark curves on the ground near its shores (`gentle_r03_top_…`), and it jumps at every
  swap.
- **The belt and the reference stand hold no structure at all at rung 7** (`belt_r07_top_…`, `reference_r07_top_…`): the
  dunes, even and valley-less — R2's work; no shore rule touches it.

**THE PANELS TO OPEN FIRST:** `shoreline_bench/plain_r07_top_R0-C0-N1-O1.png` (forty lakes: squares | noise ponds / round ponds |
ragged ponds; a chain of lakes along one diagonal in every rule), `gentle_r07_top_…` (the staircase coast | bays),
`pocket2_r07_top_…` (the washboard floor), `highlake_r07_top_…` and `highlake_r11far_top_R0-R0w-R0b.png` (the 45° stripes).

**Example.** From 150 km over the plain, N1 draws round ponds where today's rule draws blue tiles, and the ponds stay put as the
hull climbs to 700 km; at 704 km every rule's shore jumps about nine pixels. From 1 000 km over the high plateau the stripes are
the ground's own 45° washboard with lakes between its ridges — a routing fault of the 8 km solve, not of the shore.

---

### 8d. THE WASHBOARD BENCH — ruling B10 item 2 (2026-09-26, generator 21; built, run, NOT committed)

`cargo run --release -p vd-bins --example router_bench` with `vd_bins::router_variants` — an INSTRUMENT (no world code
changed). Stage 1 reads Tarboton's cone on the home moon; stage 2 solves the home planet with a LINE-FOR-LINE COPY of
`solve_full` whose drains, accumulation and (for the two-link and the fill variants) cut and deposit follow the variant; the
final routing, the lakes, the water's tree and the artifact are the solve's own. Evidence:
`docs/investigation/2026-09-26/washboard_bench/` (the census, 16 pictures).

**THE INSTRUMENT IS TRUE:** with today's D8 the copy gives the pinned artifact bit for bit (CHECK-COPY-IS-THE-SOLVE equal)
and 0 of 8 871 936 heights and 0 lake levels differ from `solve_full` (CHECK-STOCK); the copied cut, given the solve's own
one-receiver tree, equals the solve's sweep height for height (a unit test); the stage-1 D8 row repeats `grid_bias`'s
numbers of 2026-09-22 to the digit.

**THE TWO ROUTING CURES (B10 item 2), MEASURED:**

| reading | D8 today | Rho8 (seeded spread) | D∞ (two-neighbour split) |
|---|---|---|---|
| Tarboton's cone error, inward / outward, face middle (nodes²) | 57 768 / 63 | 53 934 / 275 | **9 886 / 16** |
| the same near a face corner | 244 218 / 57 | 75 944 / 226 | **33 793 / 100** |
| G-GRID's valleys (four bins; ~1.006 is no lean) | 1.205 | 1.238 | **1.116** |
| G-GRID's lakes (four bins) | 1.128 | 1.277 | 1.242 |
| the lake share | 4.828 % | 4.772 % | 4.966 % |
| the second pocket's floor (panel) | 45° ridge rows with beads | the same | the same |

★ **NEITHER CURE REMOVES THE WASHBOARD.** Rho8 helps nothing (its one draw a node is frozen over forty passes and adds
noise); D∞ improves the valleys and the cone error four to six times, but the 45° ridges on the pocket floor stand in both.

★★ **THE WASHBOARD'S CAUSE, FOUND BY A STAGE TRACE** (the second pocket's floor, 81 × 81 nodes, shaded after each stage):
the fine texture (a node less the mean of its eight neighbours) reads 3 m after the first land, 25 m after the craters,
**405 m after the FIRST erosion pass**, then 695 / 732 / 872 / 1 004 m after passes 5 / 10 / 20 / 40, its direction turning
from the regional slope to EXACTLY 45°; the pictures show one-node lines at 45° born in pass 1 and multiplying. A filled
hollow is never cut (the sweep skips it), so the lines are the DEPOSIT's: the solve carries each pass's cut down the tree and
fills the FIRST lake node the flux reaches up to its spill — and inside a filled hollow the flux runs along the flat's own
straight receiver paths, so the sediment lies in one-node lines along those paths, with a bead where each path enters. The
routing cures change the drains of the SLOPES and keep the flat's paths and the node-by-node deposit, which is why neither
touched the ridges.

**A THIRD CURE, THE BASIN FILL (measured):** the cut that reaches a filled hollow is held by the whole hollow, which fills from
its lowest nodes to ONE level, never over its spill, and only a surplus runs on (`basin_fill_deposit`; ruling W7's "the cut
is laid in the first hollow downstream" kept). The pocket floor's fine texture after 40 passes: **21 m against 1 004 m**, no
45° line (`trace_pocket2_fill_02_pass040.png`). ★ BUT THE LEVEL FILL MAKES DEAD-FLAT PLAINS, and a dead-flat plain floods
whole: the second pocket becomes ONE lake across the whole panel, the high lake becomes water blocks with straight node-line
edges (`highlake_r07_fill.png`), the largest lake grows 12 562 → 43 776 nodes, the lakes 3 868 → 1 764 patches, the lake share
5.04 %, and the planet-wide grid lean WORSENS (valleys 1.281, lakes 1.711; the finest texture's row lean 14 % → 27 %: a level
plain holds its one-step terraces along the rows). D∞ with the fill reads the same (1.335 / 1.566 / 5.15 %).

**THE SLOPED FILL, MEASURED (ruling B11; the law from a research pass: Paola, Heller & Angevine 1992, eqs. 16–17, the
braided inlet slope 13.9 × sediment / water; the fan's reach by straight chord from its inlet over its share of the hollow;
the steady profile ∫ S (1 − A(<r)/A_k) dr; fans may stand over the spill; `paola_fan_offsets`, `basin_fill_shaped`).**
- **The skip bit is needed**: without it the next sweep grades the fans away — 21–42 % of the volume over the spills survives
  a pass (the research predicted 1–7 %); with it 99.5–99.7 %.
- **The pocket floor stays clean** (13.6 m RMS after 40 passes, no 45° line), as with the level fill.
- **The ground's own facing improves** (the fourfold mode 15.6 % → 7.8 %; the finest texture's 14.4 % → 9.1–9.4 %) — fans
  spread from their mouths in every direction.
- **But the lakes still merge into giants** (the largest 45 340 nodes; share 5.1–5.2 %), G-GRID's valleys read 1.253 (fan)
  and 1.278 (D∞ + fan) against 1.205 today and 1.116 for D∞ alone, and the pictures at rung 7 barely change: the second
  pocket's window is all lake (the window stands in its flat middle; the fans rise at its rim, outside the frame), and the high
  lake keeps water blocks with straight edges.
- ★ **Two model faults the fans expose:** (1) the sweep cuts with the RAIN's discharge (plan question 4) while the fan law
  reads the RUNOFF, so 5 545 of 12 362 inlets in pass 0 bring sediment and no water and take the scree's tangent (p90 slope
  0.7); (2) the giant lakes come from the hollows themselves — closed pockets up to 11.9 km deep and 1.57 million km²,
  which no Earth basin resembles; any fill of such a hollow makes a vast flat floor, and a vast flat floor holds a vast
  shallow lake.

**READ.** The washboard is a deposit fault, not a routing fault. A cure must lay the sediment the way a real basin fills: from
where the rivers enter, the floor sloping gently down to the lowest part, which alone keeps the water — never on the inflow's
straight path (today) and never as one dead-flat level (the level fill). D∞ is a separate, measured gain for the valleys.

**Example.** From 150 km over the second pocket a pilot sees today rows of beaded ridges at 45°; with the level fill she sees one
flat lake to the horizon; the owed cure should show a basin whose floor falls gently from its rim streams to a smaller lake
in its lowest part.

---

### 8e. THE SHORE ROUND N2 — ruling B10 item 1, ruling B12; ruled by B13 (2026-09-26, generator 21; built, run, committed)

The shoreline bench (§8c) with a fourth rule, **N2**, beside N1 and O1:
`cargo run --release -p vd-bins --example shoreline_bench -- --artifact-cache <home.art> --census
docs/investigation/2026-09-26/shoreline_bench_n2_census.txt --panels docs/investigation/2026-09-26/shoreline_bench_n2`
(294 s; the artifact READ from a scratch file of the pinned generator-21 artifact, digest `1eb53c78…d2a0e4`, so the header
calls it a development run). Still an INSTRUMENT: no world file changed. CHECK-R0 reads 176 of 176 (today's rule is still the
shipped column bit for bit). The 50 panels now show **R0 | N1 / N2 | O1**. Two new readings: FINE-SLOPE-NEAR-SHORE (the drawn
ground's slope within 1 km of the shore against the raw ground's) and RAISE-OVER-RAW (how far a rule stands the dry ground
over the raw ground within three nodes of the shore).

**WHY N1 DRAWS FLAT DISCS, MEASURED:** the ridged fine octaves stand on a positive mean — **571.8 m at share one** (rungs 0–5;
513 m at rung 7, 224 m at rung 9, nought from rung 10) — so the land by every water stands `m × 572` m (about 200 m on the
gentle coast) over the ground the solve placed the water against, and every rule must lose that height near the line. N1 fades
the whole fine half over one node; that is the flat disc.

**N2 = N1's side and N1's node-scale blend, plus four changes, each measured before it was kept:**
1. **A FADE PER OCTAVE.** Each fine octave climbs from nought at the line to whole at its OWN reach, 15/8 × its RMS height
   over its RMS slope (both measured over the sphere at share one): 38 m for the 49 m wave, 308 m for the 391 m wave, 2.9 km for
   the 3 km wave, 11 km for the 12.5 km wave, 20 km for the 25 km wave. So the long waves, which carry the lift, fade over
   kilometres at their own gentle slope, and the short octaves stay to within metres of the water.
2. **EVERY NEARBY WATER FADES IT, BY A DISTANCE THAT CANNOT JUMP.** Each octave's factor is the product over the column's
   waters, and each water's distance is its first-order distance never past its node-sampled one (each node's distance to the
   nearest node of the other side). The first-order distance alone blows up where the side field goes flat, and there the long
   waves came back within a few hundred metres and stood a 200 m ridge (the gentle coast's "dark streak").
3. **A 30 m BAND** on the node words before the held read (a stated choice; the owner's word owed): the side, not the depth,
   places the line.
4. **THE SIDE HOLD.** A column the side calls dry stands over the sea by W6's share of the sea's own field, relaxed by the relief
   bound as the sea's presence thins (the lake hold's own rule), and in full wherever it carries the sea as its standing water.

**Refuted on the way (each measured, each kept in the bench as a control):** the conditioned residual bent into its room (the
first plan: the 8 km nodes ALIAS the 3–25 km octaves, so the "residual" is ±400 m of the noise's own waves; bent, it drew a flat
plain 15 km wide at W6's hold on the gentle coast; `n2_form=0`); ONE ramp for the whole fine half (at the angle of repose a
1.5 km bank 2–4 × steeper than the ground; at the ground's own measured slope, 0.139, an 8 km ramp as flat as N1 within 1 km of
the water; `n2_form=1`); a fade per octave in HEIGHT (flat for kilometres on the gentle coast; `n2_form=3`); the governing water
alone (the V-crease midway); fading only the parts over nought (the land fell flat to the hold — there the node-scale ground
stands under the sea and only the lift holds the land up); the node words as a signed distance (lean 0.32, the steep coast
flattened near the water); a smoothed mask (lean 0.09, the straightest coast, but it ERASES lakes of one or two nodes).

**THE NUMBERS (the record census; the same columns under every rule):**

| line | R0 today | N1 | **N2** | O1 |
|---|---|---|---|---|
| ★ THE DECIDING NUMBER (gentle coast, the sea, swaps 0 → 1 … 9 → 10; band max ≤ 2 px, p99 ≤ 1 px) | 4.13 / 2.27 px | 8.92 / 7.35 px | **1.40 / 0.35 px — PASSES** | 8.93 / 7.83 px |
| the gentle coast's sea at 10 → 11 / 11 → 12 / 12 → 13 | 8.4 / 4.5 / 1.4 px | 8.5 / 4.4 / 2.3 px | **0.7** / 4.8 / 2.3 px | 8.6 / 3.4 / 2.0 px |
| the steep coast's sea at 9 → 10 … 12 → 13 | 7.7 / 8.3 / 2.7 / 2.4 px | 8.5 / 4.6 / 3.5 / 1.4 px | **1.9 / 1.8 / 2.1 / 2.4 px** | 8.5 / 4.6 / 3.5 / 1.4 px |
| the lakes at 9 → 10 (plain / second pocket / high lake) | 5.5 / 8.1 / 3.8 px | 8.6 / 3.9 / 1.8 px | 8.3 / 7.9 / 1.9 px | 7.7 / 7.6 / 8.1 px |
| WALL at rung 7 (plain / gentle / high lake / second pocket) | 97 / 99 / 87 / 92 % | 32 / 92 / 126 / 37 pairs | **0 / 0 / 0** / 68 pairs | 883 / 418 / 1 808 / 437 |
| WALL at rung 3 (six stands with shores) | 100 % | 0 but the belt's 740 | 0 but the belt's 856 (16 %) | 0 but the belt's 1 016 |
| columns whose drawn water disagrees with the side, all lines | 180 017 | 768 | **7** | 740 |
| the sea over dry land / perched water / lakes that appear / lakes that flicker | 16 981 / 0 / 5 / 0 | 661 / 34 / 28 / 7 | **11 / 0 / 0 / 0** | 1 164 / 866 / 33 / 28 |
| the ground's slope within 1 km of the shore at rung 3 (the raw ground's 0.022–0.363) | the raw | 0.007–0.089 (flat) | **0.017–0.080**; the steep coast 0.075 against N1's 0.089 | 0.029–0.190 |
| the ground raised over the raw within three nodes, p99 (gentle / plain / high lake at rung 7; the steep coast at rung 3) | 0 / 0 / 0; 1 675 m | 6 / 12 / 0 m; 0 | 95 / 81 / 97 m; **935 m** | 0 / 8 / 0 m; 0 |
| the lakes' outline, pooled at rung 7 (Earth 1.12–1.40) | 1.254 | 1.038 | 1.039 | 1.116 |
| the steep coast's lattice lean at rung 7 (the pure contour 0.195) | 0.802 | 0.617 | **0.405** | 0.256 |

**THE BAND IS A TRADE (N2 with the 30 m band against N2 with none, same run otherwise):** the band passes the deciding number
(1.40 against 2.52 px), holds the gentle coast at 10 → 11 (0.66 against 8.46 px) and removes the walls at rung 7 (0 against 35 /
92 / 126); without it the steep coast is left alone — its line stays where the ground meets the sea (raised p99 17 m at rung 3
against 935 m, 43 m at rung 7 against 773 m), it keeps more texture near the water (0.134 against 0.075) and its 9 → 10 step is
smaller (0.62 against 1.90 px). The band moves a steep coast's line out over deep water by up to half a node, and the side hold
then stands that strip at the sea's level. ★ THE PICTURES FAVOUR THE BAND even there (`coast_r03_top_…`, `coast_r03_oblique_…`,
and the same views of a run with no band): with no band the sea spreads past its node's square, 60 % of the way to the land node,
pushed by the height ratio (3 km deep against 2 km high), and the shore shows a flat band and a dark pit; with the band the
line sits midway, near today's square but rounded, and the land is textured to the water. The raise it reads is that strip —
land where the raw ground drops under the sea. Which of the two lines is "true" the node data cannot say; the owner's look
decides.

**WHAT THE PANELS SHOW** (`shoreline_bench_n2/…`, rungs 3, 7 and 11, top and oblique): at rung 3 (a pilot landing) N2's
ground keeps its texture right up to a smooth shore where N1 shows a flat, textureless band about 4 km wide with straight
edges (`highlake_r03_top_…`, `gentle_r03_top_…`); from the oblique eye the steep coast is textured hills meeting the water under
N2 and a flat plate with a dark pit under N1 (`coast_r03_oblique_…`); from 227 km (rung 7) N2's water is N1's round ponds and
smooth coasts (`plain_r07_top_…`); on the steep coast N2 draws a diagonal of rounded steps where N1 draws the node staircase
with dark notches (`coast_r07_top_…`, `coast_r07_oblique_…`). A faint straight line runs along some node lines in every rule,
today's too: the node-scale ground's own interpolation bends there, and a 16-grey hillshade shows it where the texture is weak.

**STILL RED OR OPEN (DEFERRED):** the band's trade on steep coasts (above); the long waves' troughs filled near the water (N2
stands 95–190 m over the raw ground at p99 in a lowland within their 11–20 km reach — the price of fading toward nought; R2
and R4 own the cure); a rounded bump at every node on a steep coast; NARROW WATER at a far rung (an inlet or a lake about one
far column wide flickers under the majority fold: the gentle coast at 11 → 12, the plain's and the pocket's lakes at 9 → 10 —
slice 0b's per-water fold with a crossing byte, new data, the owner's SL6 question); the band shrinks deep small lakes (the
plain at rung 9: 16 of N1's 20 bodies); the lakes' outline stays too smooth (1.04: R2's 1 km bays); the lift itself (R4 with
R2); and the WALKING-SCALE OCTAVES ARE UNDER A METRE (at share one the 391 m, 195 m, 98 m and 49 m waves stand 2.1, 0.7, 0.2 and
0.1 m RMS against 127 m for the 3 km wave: a pilot on foot sees swells, not texture — the owner's look, not a shore fault).

**Example.** A pilot lands on the gentle coast. Under N1 the last 4 km to the water are a smooth grey plate that ends on a
straight line. Under N2 the ground's swells run down to the beach — the 25 km swell fades over its 20 km, the 3 km one over its
last 3 km, the 49 m ripple over its last 38 m — and the coast stays put as the hull climbs to 1 400 km, where N1's coast jumped
nine pixels at 704 km. The price: a lowland 12 km inland, a trough of the 25 km swell, now stands 190 m higher than the raw
ground put it.

### 8f. STEP 4's S0 — THE BUILD'S MEASUREMENTS (2026-09-26, generator 21; the bench, no world change; NOT committed)

The build design (`docs/investigation/2026-09-26/n2_build_design.md` §10) holds every number; its censuses sit beside it.
ONE LINE EACH:
- **Items 1–3** (before ruling B14): the reach law (C_smooth 0.7723, C_ridged 0.9107) keeps every N2 verdict; the far data
  and the empty globe; the pocket variants. Ruled by B14.
- **Two sizes corrected after B14:** the band's rule had an off-by-one (a wet node one metre under its water was left out):
  217 742 band nodes, **0.631 MB** (was 0.588); and the shipped far counts' unit is the NODE SQUARE (a rung-13 column):
  192 271 squares, **1.100 MB** (was 0.636 MB per mixed cell). With the head: about 1.91 MB beside the 2.2 MB mask.
- **Item 4, the one naming rule:** 0 of 16 748 lines move at rungs 8–13; the two rules name the same water on all
  10 524 872 folded columns.
- **Item 5, the far windows (rungs 13–18, 8 300 km):** the sample count pyramid is EXACT (four checks green, each with a
  failing control) and N2 over the shore band is N2 over the rows, bit for bit, at every far rung. Two far defects of N2
  found and cured as named choices (the owner's word owed): THE WET TIE (from rung 14 a column's centre is its node cell's
  middle, where a straight coast's clamped words read exactly nought — a sea column 1 067 m deep was drawn as dry land at
  the sea's level) and THE LONE COLUMN (a far column with no water in its block fell back on the land rule and stood under
  the sea it reads). With both: the far lines against today's rule — WATER-STEP 0 (today's up to 385), the sea over half as
  many dry columns at rung 13, the wet area steadier; the far shore step RED for both alike (the far coasts change their
  topology); and the LAKES' EDGES FLICKER MORE under N2 (260 of 693 bodies against 53 of 714 at rung 14) — one-column
  fragments of big lakes under a majority on nested footprints: the narrow water of B13 item 4, measured at the far rungs.
  The two cures change 2 of 16 804 near lines (one a cure: the 7 ties of risk 16).
- **Item 6, the seam and the corner:** 223 node pairs straddle a cube edge with a coast; ONE cube corner is coastal (Q12
  applies here). On the busiest coastal edge N2 is SEAMLESS (0 pairs differ at rungs 3–11; the step across the edge is the
  step inward; no red line), while TODAY'S RULE draws its shore ON the seam: a lake at 6 968 m on one face, dry land at
  7 300 m on the other, a cliff of about 290 m along the cube edge (21 red lines, all today's).

**Example.** A pilot flies along the cube edge north of the steep coast at rung 7 (about 227 km up). Today's shipped rule
shows a straight cliff about 300 m tall exactly on the edge, a lake below it on one face and dry hills on the other. Under
N2 the hills run across the edge as they run anywhere else.

**RULING B16 AND ITS DESIGN (2026-09-26/27; `docs/investigation/2026-09-26/far_water_seamless_design.md`, written by
workflow `wf_34d04e10-b3b`: three maps, three designs, two adversarial reviews; NOT committed).** The owner refused all
three far folds (*"No flicker or changing of the shapes between rungs at all"*). THE CAUSE: every fold decides a far
column wet or dry by a threshold on nested counts, and no threshold on nested footprints holds a small piece of water
still. THE RECOMMENDED DESIGN D (the rung-free skin with the lid): past 111 km a pixel's water colour is the SHARE of
N2's own 128 m samples under the pixel's footprint, from one integer pyramid that nests exactly, so no rung decides where
water is and nothing can flicker; nearer than 55.6 km W18's crisp sheet stays and its water decision MORPHS across each
band (a shore slides once instead of popping); from rung 14 the far surface is "the lid", the mean visible surface, with
no side, fold or hold; and the renderer's own pops go first (one band buffer that the water reads too — today the water's
materials are never rebound, `crates/client-render/src/terrain.rs:1921-1985`, verified; the water's culling box; an
arrival ramp). WHAT REMAINS: sub-pixel water shows as a tint; a near shore slides once per band by N2's own step (the sea
≤ 1.46 px, lakes up to 3.29 and 4.79 px, MEASURED); the land's relief morphs across each band, as today. NEXT: slice K0,
the skin bench, then the owner's questions Q1–Q8 on its numbers and panels, before S1.

**SLICE K0, THE SKIN BENCH (2026-09-27; the design note §9; the bench, no world change; NOT committed).** Every judged line
is GREEN on the four stands in the design's own form (half-cell windows, a 22-texel margin) ONCE THE SHADER CHOOSES ITS OWN
LEVEL by the Vulkan specification's rule: the pyramid and the skin exact (SKIN-NEST, SKIN-GRID; AREA-NEST exactly 0 at every
far swap), 268 of 268 front lines at 0.000 R8 steps from the nadir to 86°, both climbs at 0.000 against the one pyramid
(today's box fold: 175 and 174 steps), the lid's step at most 0.73 coarser cells, no pocket basin lifted. Under the GL
extension's rule (a probe one level finer than the pixel) the same windows pulse up to 54 steps at the swaps and need a
quarter-cell texel: 3.6 times the memory (the new question Q9). THE RIM past 86.4° (the last rows of a low pilot's
skyline): 88° closes with twice the margin, 89° with four times; the far page past the rim is seamless but erases the near
coasts. THE MEMORY of the client's own chunk set: at most 17–79 MB of windows per stand (the high lake 79 MB at 150 km),
plus an 11.3 MB far page. THE LID: today's far land flips its hold with Lambert steps of 4–21 % (Q2's red, MEASURED); the
lid has none; the interim T~ stands 0.107 px off at rung 14, so Q3 turns to yes (48.9 KB). The crisp sheet hands over to the
skin with a p99 of 13–19 % (Q5). The patterns on the globes are the world's: the rebound's 16-node blocks (W10, MEASURED
below), the square lakes (W2), the grid lean (W8).

**RULING B17 (2026-09-27):** Q9 — the skin's shader chooses its own level (the Vulkan rule, its own probes) with the
design's half-cell windows; Q8 — the rim is sized at 86.4° now and judged in the flight; K0 committed.
**RULING B18 (2026-09-27), after plain answers:** the lid, yes — MEASURED (LID-RELIEF) as a height at every rung that keeps
each dry column's ground and today's relief within 1–3 % (the owner's condition: *"I'd have heights at any rung"*); the
dry word ships (48.9 KB, SL6 yes); R2 now, the near slides judged in the flight; the hand-over by the pixel's size; slice
0b retires; the arrival ramp 0.5 s; Q1 — the far look, yes. Design D is ruled whole; NEXT: slice R1 (the renderer's
own pops).

**SLICE R1, THE RENDERER'S OWN POPS (2026-09-27; the design note §10; built, measured and committed `ba72d01`).** R1a: one band
table per realm that every terrain material reads, written by the render world every frame — the water now fades on
its ground's band, and the 5 % band jumps are gone; the stands' pictures and frame cost are unchanged (MEASURED against
HEAD). R1b: the water sheet carries its own culling box. R1c: a late chunk enters on its stand-in's surface and rises
over 0.5 s — on a still eye while the rings stream in, the arrival steps past 3 levels fall from 1 040 to 78 pixels;
the large steps that remain are WATER DECISIONS (a finer chunk lands with sea where its stand-in drew land), which are
R2's and the skin's. Found by the first ramp test: a top-rung chunk has no stand-in and enters whole.

**Example.** A pilot climbs over the high lakes from 7 500 to 60 000 km. Under the skin the 5 882 m lake's piece reads 71,
60, 48, 41 and 50 % water on the way — one smooth curve through four swaps. Today's box fold reads 72 % just before the
14 → 15 swap, 19 % after it, and 100 % after the 15 → 16 swap.

---

## 9. THE REFERENCE TARGET — the checklist every step reports against

**THE REFERENCE STAND.** One more stand beside the belt, the coast and the plain, framed like the reference: an eye
~400 m over its local ground on a high point near the belt's range (the home planet needs ~373 m to see 50 km of
ground, DOC 01 §2), looking across valleys toward the range 30–60 km away, a ~55° field of view (DOC 11 §1), the sun
low and across the view. **POSE (chosen by `reference_stand`'s rule, 2026-09-24, generator 19):** node 8 857 505 (face
NegZ, node 161, 1 204), direction 0.631321 −0.422643 −0.650236, 131 km off the belt aim; the ground 8 306 m over the
ladder radius (~4 740 m over the sea), the eye 400 m over it; the look at bearing 243° of the eye's tangent basis
(direction 0.690995 0.687205 0.224222), the view axis −12.4°; the sun wanted 12° up and 120° off the nose
(`VD_STAND_SUN="-0.504935 0.076557 -0.859755"` from the right). The spawn line is in `step1_census_gen19.txt`.
⚠ THE RULE PICKS A SUMMIT: the eye stands over its ring by ~700 m and looks DOWN on its range, while the reference looks
from a lower point toward taller snowy ranges. The owner's look at the picture decides whether the rule changes.

★ **A SECOND REFERENCE FRAME (the owner, 2026-09-25: *"As a reference that we need to get to is the"* picture, with
*"After those fixes please make sure that you've also checked all visuals"*).** Kept outside the public repo like the
first (ruling B6); described here so the checklist can read it. A viewpoint on a tall pale rock pillar high over a wide
valley country, looking across it to a far range under a cloudy sky:
- **the valleys**: a dense web of branching valleys and ridges at 1–5 km, the slopes dark with forest in patches, the
  valley floors and the tracks lighter; one winding river corridor and small bright lakes in the far valleys;
- **the relief**: hills a few hundred metres over their valleys in the middle ground; snowy peaks and a long snowy ridge
  on the left; a far range with steep ROCK TOWERS and mesa-like blocks on the horizon (8f's third dimension);
- **the dressing**: conifer forest as a mass with clearings (8e + the art assets), snow on the high ground and on the
  rock pillar's top (8e), settlements in the valleys (not the terrain arc), cumulus clouds and a hazy far range
  (the weather plan, the sky's haze);
- **what it has and we lack today** (the pictures of §8b and the bench's panels of §8c): no branching valleys at 1–5 km
  (we draw dunes — R2/R3), no river corridor (the drawn rivers are retired, W16 A), the lakes on the grid (squares,
  and chains along a diagonal — step 4's edge, and the grid lean), no forest, no snow, no rock towers, no clouds.

**Example.** From the first reference's summit the pilot sees ranges; from this one she sees the valley country under
it — the believability arc owes the valleys (R2, R3) and the water in them (steps 2–4); 8e and 8f owe the rest.

★ **THE THIRD REFERENCE FRAME (the owner, 2026-09-28, ruling B23: *"this is the reference"*, with *"We need it very
believable, but fully generated, not custom built, as all those laws should be applied to other planets and moons"*).**
Kept outside the public repo like the first two (`/Users/maxim/Downloads/Everything-we-Know-About-Crimson-Desert-Featured.webp`).
An eye a little over a forested hill looks across a green valley country to far ranges under a blue sky with cumulus.
The distances are ESTIMATED from the picture, not measured:
- **near (to ~2 km)**: forest as dense masses with clearings; grass slopes with pale boulders and bare rock where the
  soil is thin; a small pond; tracks; fields in rows along the contours, a castle gate, a village and a white walled town
  (built things, not terrain: players build them);
- **middle (~2–20 km)**: rolling forested hills a few hundred metres over their valleys; RED-BED BADLANDS — mesas, buttes
  and tall thin rock pillars with near-vertical faces; a dark, jagged rocky ridge with forest on its lower slopes;
- **far (~20–60 km)**: a snow-covered alpine range with sharp peaks (left); a hazy blue range with a steep-sided massif
  (right); the haze grows with distance;
- **what it teaches**: four ground provinces stand within one view — a humid forested lowland, red layered rock cut into
  towers, a dark crystalline ridge, and an alpine range over the snow line. So the provinces, the rock beds and the
  climate must change on a scale of tens of kilometres, and the laws (not a painter) must make each of them;
- **what it has and we lack today**: forest and grass, rock colours by rock kind, bare rock where the soil is thin, the
  rock pillars and mesas (8f), the snow on the high range (8e reads the ice bit), the pond (the water fill), the clouds.

**Example.** The picture's red pillars come from a hard cap over soft beds, cut by water; the same law rounds the granite
hill under the eye, and on an airless moon it makes no pillars at all. That is the test ruling B23 sets for every law.

**THE SKYLINE NUMBERS** (11_reference_trace's rule, per 60° of bearing):

| reading | the reference | ours |
|---|---|---|
| breaks at 0.25° | 2.5 – 5.5 | **0** (the reference stand, 55° sector and 360°, generator 19); 0 at M1b; **0 at generator 20** |
| breaks at 0.50° | 0.0 – 3.3 | 0 (generator 19); 0 (generator 20) |
| largest rise over the ±5° trend | 0.43° – 1.07° | **0.200°** (generator 19); 0.054° – 0.064° at M1b; **0.096°** (generator 20) |
| the skyline's range over the view | 4.87° – 7.49° | **1.21°** (generator 19); **0.90°** (generator 20) |
| the relief 30–60 km away | ridges 1 500 – 3 000 m tall (01 §2) | 1 988 m (shipped ground, generator 19); 1 612 m (generator 20) |

★ **STEP 2 MOVED THE REFERENCE STAND'S NUMBERS AWAY FROM THE REFERENCE** (ruling B6 item 2 asks each step to say so):
the pose rule re-picked the stand with the field — node 8 857 509 (4 nodes from generator 19's), the eye 8 327 m over
the ladder radius, the look at bearing 27° — and its skyline is flatter: the largest rise 0.200° → 0.096°, the range
1.21° → 0.90°, the relief 30–60 km 1 988 → 1 612 m. Step 2 changed the water, not the relief; the new pose stands on a
slightly different summit. The spawn line and the sun for the picture are in `step2_census_gen20.txt`. The picture
itself is OWED (§8b).

**THE FEATURES** (scales from 01 §2):

| in the reference | its scale | who supplies it | state today |
|---|---|---|---|
| snow-capped ridges on the skyline | 1.5–3 km tall, 30–60 km away | the solve's relief (8c) + R2's ridges + the snow (8e reads the ice bit) | relief at 16+ km only; snow from a placeholder |
| valleys that join into drainage | 200–800 m deep, 1–5 km apart | R2 (to ~4 km), R3 (1–5 km) | ❌ noise, no drainage (§5) |
| hills that are ridges, not ripples | 1–5 km | R2 + R4 (noise only below the solved level) | ❌ the dune bump (§5 D3–D5) |
| a lake in a valley | ~1–3 km | step 2 (budget) + step 4 (shoreline) + R3 (scale) | ❌ 8 km squares, too few (§7) |
| a river with a valley floor | 20–100 m wide | R2/R3 + step 6 (outlets) + 8o (the surface) | ❌ none drawn |
| cliffs, rock pillars, mesas | 20–200 m vertical | 8f | ❌ not built |
| bedded rock in the faces | bands 1–20 m | 8d beds (built: hardness, cap-rock bench) + 8f faces | partial |
| forest as a mass over hillsides | canopy 15–30 m | 8e biome + V4 art assets + the canopy fold | ❌ not built |
| long shadows across the slopes | kilometres | the far shadow (8s, the `perf` tree) — wanted, NOT a prerequisite (B6.5 amended) | ❌ no shadow above 3.5 km |
| blue haze with distance | 20–50 km | 8s | ✅ built |
| clouds | 1–8 km up | the weather plan | ❌ not built |
| detail to the horizon | ~50 km | the ladder | ✅ built |

**Example.** After step 3 the reference stand should show ranked ridges with valleys between them, and the skyline
count at 0.25° should rise from 0 toward 2.5–5.5. If a step turns a gate green but moves the reference-stand picture
AWAY from the reference, the step's report says so (ruling B6).

---

## 10. Where the docs and the code disagree (fix the doc when the step touches it)

- The rulings say the noise band is "under 8 km"; the code makes it under 32 768 m (`body.rs:94-96`); the comment at
  `body.rs:86-92` says 8 224 m / 32 896 m.
- W14.3 describes `FieldRead::fine_ceiling` and `cut`; W16.1 deleted them, and the code agrees with W16.1.
- `river.rs:14-15` and W16.1 say the solve uses the width law; nothing calls it outside its tests.
- ~~`artifact.rs:1053-1055` says a land column beside a lake takes the lake's level~~ — FIXED by step 2: the doc of
  `column_water` now states the land rule (the sea, or no water inland; never a lake's word).
- ~~`lakes.rs:40-41` says the northern hollow "takes a river off the range"~~ — TRUE since step 2 (the watershed).
- ~~`drain_census.rs:3-8` says it counts minima "on a drainage line"~~ — FIXED 2026-09-24 (the header now states its blind spot).
- W11's "a brim-full lake has no dry catchment left to feed it" describes the gen-19 rule, not Fill-Spill-Merge; since
  step 2 the code feeds each hollow from its watershed.
- The step-2 plan said the drainage-area river rule reads "the same river set as at gen 19"; MEASURED it does not (the
  step-1 rule weighted a node by its own rain): the census prints both.
- W14.4/W14.6 say the octave spectrum ends at 781 m; the fine octaves reach 48.83 m (781 m is the ridged band's floor).

---

## 11. Questions still open for the owner

1. ~~The measuring bench~~ — ANSWERED (B6.5): the `perf` tree is testing; step 1 runs when it is idle.
2. ~~The pictures~~ — ANSWERED (B6.5, amended): *"We can go without long shadows for now"* — the pictures are judged as drawn, each captioned "no far shadow".
3. ~~An inland hollow under the sea's level~~ — ANSWERED (B7): a closed basin by its budget; the sea over the connected ocean. MEASURED: 148 pockets, 3.2 million km², the
   largest 1.35 million km² and 11.8 km deep — enclosed seas, not puddles.
4. ~~The discharge row~~ — ANSWERED (B7): the runoff, over the final receivers.
5. R2's skin: which octaves stay below the solved level and how tall; does the placeholder roughness retire (T9);
   may each octave get its own rotation (every address moves)?
6. From earlier rulings, still open: the W6 quarter, the W5 cap share, the W17.10 statistic (max or p99).
7. **Step 2's own questions** (plan §9; each BUILT as the plan recommended unless stated, the owner's word owed):
   Q1 the ocean = the largest connected water, ties to the smaller index (built); Q2 a pocket's air on its own ground
   (built); Q3 the discharge row — A, the runoff over the receivers literally, is BUILT (B7's words); B, the budget's
   own water, is recommended and ties to W11 in §7 (MEASURED after the review fixes: the row carries 1 607 km³/yr to
   the sea that the budget holds) — ★ ANSWERED B (ruling B8 item 2), ★ BUILT as plan step 2b (generator 21: the row the
   cascade's to the unit, §7 W10); Q4 the passes cut with the rain (unchanged); Q5 the dry-land hold (built: near the
   sea W6's lift, inland only over the sea's level, and a pocket's floor its own word — MEASURED G-RUNG-HOLD 19
   columns, 5 after the review fixes, §7); Q6 SHIFTED lakes (a one-pixel bound read by the census: 0.016 px); Q7 the
   coast bit as the storm's reach — NOT built, the coast bit still reads `|z − sea| ≤ band` on every node, a pocket
   floor near the level included (the beach now reads the HOLD, so a floor under the sea's level is no beach); Q8 the lakes' sea fixed
   point (built: 1/16 m, at most 4); Q9 the first land's pockets (MEASURED: 3 pockets, 17 799 nodes; the province rule
   names a dry pocket's continental floor a SHELF, unchanged).
8. ~~**New by step 2:** should the shipped receivers follow the budget's water (§7 W11)?~~ — ANSWERED (B8 item 2, with
   question 7's Q3 choice B): yes, before R2, as plan step 2b.
9. ~~The order of the edges and R2~~ — ANSWERED (B8 item 1): the edges (step 4) before R2. ~~R2's start~~ — ANSWERED
   (B8 item 3): slice 0, the bench and a hillshade for the owner's look, before any bake service.
10. **New by step 2b (2026-09-25): THE LAKES OVER THEIR CEILING.** To make the shipped row the budget's own water
   (B8 item 2) the cascade had to follow the ground (plan questions 1 and 2, choice A) — MEASURED, that alone makes the
   row exact (V3 below). The flats were swept from their drains (question 3, choice A) for item 1's flat directions and
   to close the 8 795 leaves of zero depth that held 462.7 km³/yr on flats that drain — NOT for the row (corrected by
   the review, 2026-09-25: this item said before that the row needed the flats). With the flats and the brim law the
   lakes cover **4.828 %** of the land against G-LAKE-SHARE's ceiling of 4 % (ruling B3; 3.510 % at generator 20). MEASURED attribution (§7 W11): 3.510 %
   → 4.162 % (the steepest open side and the ground's way to the sea) → 4.741 % (the flats) → 4.828 % (the brim). The
   plan's own risk line says: over 4 % is red, stop and report. The choices:
   A. **Keep all of step 2b and rule on the ceiling** (the budget is Fill–Spill–Merge's own and every B8 row gate is
      green; G-LAKE-SHARE stays RED until the owner restates the ceiling or a later law — 8e's climate — moves the water).
   B. **Keep only the water's tree over generator 20's budget** (questions 1–3 choice B): G-LAKE-SHARE 3.510 %, but the
      row into the sea is 188.2 km³/yr short of the cascade's and 632 closed bodies carry more than they hold (MEASURED),
      so B8 item 2's "the row's sum into the sea equals the cascade's" does not hold.
   C. **Keep A's laws and look for a law the budget still lacks** before the ceiling is read again, each candidate
      measured before any number moves (T9: no drawn number); none is named here, because none is measured.
   D. **Keep questions 1 and 2 (choice A) and drop the flat sweep and the brim** (`step2b_census.txt` V3, MEASURED;
      added by the review, 2026-09-25): the row EXACT (ROW-SEA equal, ROW-HELD 0 of 10 342, 0 of 4 982 closed hollows
      leak), G-LAKE-SHARE **4.162 %** (still over 4 %, by 0.162 points instead of 0.828), G-GRID-VALLEYS 1.093 / 1.132
      outside the filled hollows (1.205 / 1.337 with the sweep). ITS COST: a flat is swept in index order again, so the
      8 795 leaves of zero depth come back (at generator 20 they held 462.7 km³/yr on flats that drain), a filled flat's
      water ENDS at such a leaf, and where it runs on its direction follows the index tie-break, not the drain; V3 ran
      before the saddle's own-descent order, and what that order moves without the sweep is UNMEASURED.
   ★ A MEASURED FACT FOR ALL FOUR: no measured variant that keeps B8's exact row stays under the ceiling; the smallest
   is D (4.162 %), and the flats and the brim add 0.666 percentage points on top of it.
   ★ ANSWERED 2026-09-25 (ruling B9 item 1): A — keep all of step 2b; the ceiling is read again on the pictures after
   the shoreline step. RECOMMENDATION WAS: A — the laws are the published ones, the rows agree with the budget exactly, and the ceiling is a
   believability bound whose owner is the owner; the pictures after step 4 show whether 4.8 % reads as too wet. But
   read item 11 with it: the flat sweep that A keeps does not yet meet item 1's flat law.
11. **New by step 2b's review (2026-09-25): ITEM 1's FLAT LAW IS NOT MET.** The plan says the directions over a flat
   lake surface or a filled flat must not lean on the lattice, and G-GRID reads them. MEASURED (gen 21): G-GRID-VALLEYS-
   BY-CLASS reads the flats 1.470 and the spilling lakes 1.553 against ~1.006, and G-LAKE-WALK reads a mean error of
   14.07° against test T9's 12° — both printed NO-BAND before the review, both RED now. Like for like, the flat sweep
   made the aggregate WORSE (V3 1.093 → 1.205), and the walks lean 1.605 where the lakes' own straight lines to their
   spills lean 1.425. Read in the code (`lakes::flats`, `flat_step`): each flat node aims at ONE target, its nearest
   drain by the summed chord — Barnes, Lehman & Mulla's first field only (DEFERRED "THE FLAT STEP READS ONE OF
   BARNES' TWO FIELDS"). NOT CURED by the review: a cure changes the flat step, which moves which hollow a flat's
   water reaches, so it moves the budget and the lake share on top of item 10's open question; whether Barnes' two
   combined fields read under 1.05 on node-square flats is UNMEASURED. The choices:
   A. **Cure the flat direction before step 2b is committed** (Barnes' two combined fields, or a target that does not
      collapse onto one nearest drain), measured one change at a time against V3 and today, then item 10 read again.
   B. **Commit step 2b with the flat law RED** and register it for step 5 (G-GRID on the R2 field, with the D8
      decision), where the flats are no longer node-square pits of the 8 km solve.
   C. **Restate the bound** for a lattice whose flats and lakes are node squares (for example the lakes' own straight
      lines, 1.425, as the lake class's control) — the owner's word, because a bound set after a reading is not a gate.
   ★ ANSWERED 2026-09-25 (ruling B9 item 2): commit step 2b with this RED, and cure the flat directions BEFORE R2
   carves any valley (G-LAKE-SHARE read again with the cure).

---

## 12. Change log (newest last; one line per change that touched this file's items)

- 2026-09-24 `e69ed91` — written from the read-only workflow `wf_1780e367-7e9`; plan agreed in general (ruling B6).
- 2026-09-24 `e69ed91` — the owner's answers (B6.5): the bench waits for the `perf` tree; the far shadow becomes plan step 0.
- 2026-09-24 `e69ed91` — B6.5 amended: *"We can go without long shadows for now"*; plan step 0 removed, the far shadow stays in D-TERRAIN-8.
- 2026-09-24 `e69ed91` — step 1's four instruments WRITTEN (not built, not run; §8a); G-HYPSO and G-RIVER have instruments; the `drain_census` header fixed.
- 2026-09-24 `af21326` — rebased onto main (the `perf` tree's merge; no generator change); step 1's instruments built, linted, proven equal on the three moved tools, and RUN: numbers into §2, §4–§9, `step1_census_gen19.txt`; the reference stand's pose recorded; the pictures owed.
- 2026-09-24 `af21326` — the four "before" pictures (§8b, `pictures/`); the client's eye-ground defect found and cured (§3a); the picture gate registered stale since 8c.
- 2026-09-24 `af21326` — the eye-ground cure reworked after its review (the water sheet, one lookup order, the ruler's key, two guards of the defect) and PROVEN in flight on the reference stand (§3a).
- 2026-09-24 — committed on branch `game` in two commits: the eye-ground cure, then step 1 (the instruments, the numbers, the pictures and these documents).
- 2026-09-24 — §3b: the dark tears at a ring's far edge measured (closed caves shaded as caves) and cured; two instruments (`morph_normal_probe`, `ray_speck`).
- 2026-09-24 — §3c: the fast-low-flight cracks measured (skirts shorter than the coarser sink) and cured; skirts hang into the rock their edge stands on (the owner's editing question); `skirt_gap`.
- 2026-09-24 — the owner's window flights confirm §3b and §3c; committed.
- 2026-09-24 — ruling B7: the inland pockets are closed basins, the discharge row is the runoff; step 2 built and R2 designed in two tracks.
- 2026-09-25 — step 2 BUILT (not committed): generator 20, artifact 8; the connected ocean, the watershed and the cascade, the runoff row, the level-1 lake word, the inland column; pins re-recorded; §2, §3, §4, §5, §6 T5 T7, §7 W3 W4 W6 W10 (+ W11 new), §8, §8a, §9, §10, §11 updated from `step2_census_gen20.txt`. Gates MEASURED green: `terrain-pin` (debug, release, native), `artifact-pin`, `charter-pin`, `gpu-drift` (5 979 of 5 979 boxes); coverage of vd-recipe and vd-terrain: 0 misses on the lines step 2 touched, 103 misses elsewhere (the HR5 pass ruling B4 owes); the pictures OWED.
- 2026-09-24 — R2 designed (`r2_design.md`) and attacked: 23 findings open in its §16; slice 0 (a measured bench and a hillshade for the owner) before any service.
- 2026-09-25 — step 2's review findings applied (NOT committed): the pocket's own mask word (G-POCKET-HELD 0; G-RUNG-HOLD 19 → 5 at 9 → 10), far chunks wait for the coast mask, the beach reads the hold, the connected sea states an unsettled answer, the lakes' sea fixed point extracted and tested, the cascade's skip over full rings, the instruments read each column's own water, the census's land is every node that is not the ocean, the row-against-the-budget line (question 3 B still owed); DEFERRED D-TERRAIN-9 entries for the far-swap lake losses, the row, the unsettled sea and the far view. The artifact digest re-recorded (the mask's word 2); the sea, the share, the golden fields and the identity unchanged (MEASURED by `golden_z_record`); `artifact-pin` and `terrain-pin` (debug, release, native) green. ★ THE HR5 BASELINE (review finding 12), `coverage_gate.py` over `cargo llvm-cov --branch -p vd-recipe -p vd-terrain` (the `coverage-fast` filters, nightly-2026-06-06): at HEAD `a985e5c` 137 real misses (81 lines, 56 branches; 339 tool rows), every one in vd-terrain — position.rs 34, solve.rs 31, artifact.rs 28, height.rs 11, climate.rs 11, lakes.rs 6, craters.rs 6, land.rs 4, chunk.rs 4, strata.rs 2; with step 2 and its review fixes 113 real misses (65 lines, 48 branches; 284 tool rows) — position.rs 34, artifact.rs 22, solve.rs 13, height.rs 11, climate.rs 11, craters.rs 6, land.rs 5, chunk.rs 5, lakes.rs 4, strata.rs 2. Compared by file and line text: 26 of HEAD's misses gone, 2 new ones, both a short-circuit in test code, removed and MEASURED covered. vd-client's coverage (Tier-A as well) is UNMEASURED.
- 2026-09-25 — step 2 checked after its review fixes: `cargo clippy --workspace --all-targets -D warnings` clean; `gpu-drift` (5 979 of 5 979 boxes) and `charter-pin` (4 of 4) green again on the fixed tree. The step-2 PICTURES taken on the four "before" poses plus a new pocket stand (§8b): the lakes exist and the pocket is a dry basin, but every small lake draws as an 8 km square (T4); the owner's word asked on moving step 4's edge law before R2.
- 2026-09-25 — ruling B8 (the owner chose each recommended option): the order becomes 1 → 2 → 2b → 4 → 3 → 5 → 6 → 7 (the edges before R2; the rivers follow the water as step 2b); R2's slice 0 first; step 2 committed as generator 20's checkpoint.
- 2026-09-25 — step 4 (the shoreline) designed, v1 (`shoreline_design.md`), and attacked: 23 findings (6 HIGH) open in its §18; a v2 round started (read-only) that answers them and measures two variants in slice 0.
- 2026-09-25 — step 2b BUILT (NOT committed): generator 21, artifact 9; the water's own tree and the budget's own row (`lakes::water_tree`, `MacroSolve::follow_the_water`), the cascade's steepest open side and the ground's way to the sea (`lakes::open_side`), the flats swept from their drains (`lakes::flats`), the brim; §2, §3, §4, §7 W10 W11 (+ "MEASURED (step 2b)"), §8 row 2b, §11 items 7 and 10 updated from `step2b_census.txt`. MEASURED green: G-RIVER-DESCENT 0, W10 0, ROW-SEA equal, ROW-HELD 0, the checks 0; RED: G-LAKE-SHARE 4.828 % — the plan's stop condition, the owner's word owed. Pins re-recorded by their own tools (`golden_z_record`, `VD_ARTIFACT_RECORD=1 … home_artifact_pin`; `DECLARED_PIN` from its failing assert, it has no recorder); the solved heights, the sea's metre, the ocean share and the identity's measured half unchanged (MEASURED); `artifact-pin`, `terrain-pin` (debug, release, native), `charter-pin`, `gpu-drift` (5 979 of 5 979) green.
- 2026-09-25 — step 2b VERIFIED on the finished tree (NOT committed; one job at a time, release builds): `step2b_census.txt` ASSEMBLED from final runs of `lake_census`, `shipped_drainage`, `shore_teeth`, `reference_stand`, `artifact_diff` and `golden_z_record` (11:41–12:00). `lake_census`'s CENSUS lines equal the earlier step-2b run line for line (G-LAKE-WALK is now a reading, NO-BAND: test T9's 12° bounds a ROUND lake, the planet's lakes are node squares). `golden_z_record` wrote the golden file byte-identical, the identity, the sea (3 591 m), the share (7 811) and the digest unchanged; `artifact_diff` 0 in the solve's heights, the rows' heights, the province, the pyramid's heights and the sea's metre. `reference_stand` unchanged; `shipped_drainage`'s coast stand and both `shore_teeth` stands MOVED (`pick_stands` reads the discharge class; the largest lake grew), §4. Green: `cargo test --release` on vd-terrain (257 + the pins; 258 under coverage after the two tests below), vd-recipe, vd-bins `--lib`, vd-client; `artifact-pin`, `terrain-pin` (debug, release, native), `charter-pin`, `gpu-drift` (5 979 of 5 979); `cargo clippy --workspace --all-targets -D warnings`; `cargo fmt --check`. ★ HR5 (`coverage_gate.py` over `cargo llvm-cov --branch -p vd-recipe -p vd-terrain`, nightly-2026-06-06, after `llvm-cov clean`): the first run found 2 misses on lines step 2b touched (the closed flat's rim test never met a corner's missing eighth neighbour; the empty ring never had an open first hollow) — two tests added (`a_closed_flat_round_a_cube_corner_is_one_hollow_with_its_pit_at_the_corner`, the third case of `a_saddle_of_three_sides_pours_into_its_steepest_open_side`); the second run: 111 real misses (65 lines, 46 branches) against HEAD's 113, 0 on a touched line, 0 new by file and line text. The far-swap lake losses corrected to 4 501 (was written 4 497).
- 2026-09-25 — step 2b's review findings applied (NOT committed; no generator change, the census numbers unchanged but the verdicts and one new line): G-GRID-VALLEYS-BY-CLASS and G-LAKE-WALK carry real verdicts and read RED (the flat law of item 1 is NOT met, §11 item 11 new; §2, §3, §4, §7, §8 row 2b corrected, and the report compares G-GRID with V3, not with generator 20's routing tree); §11 item 10 corrected (the row never needed the flat sweep; option D, V3's 4.162 %, added) and the B8 note in the ruling file with it; `Depression::outflow` deleted (it counted a shared saddle's water twice; T1 reads `passed`, T7's second case reads the row at the shared saddle); the split's chance has its own test (`the_split_takes_the_farther_neighbour_with_the_chance_p1_over_p1_plus_p2`, observed failing with p1 and p2 swapped: 12 737 of 20 000); T9's comment states its f64 cosine; the sea's shift MEASURED in sixteenths (57 453 at gen 20, 57 449 at gen 21, from 57 462; tag.rs and §7); the coast, the plain and the lake stand PINNED and both instruments re-run on them (§4). DEFERRED: the flat-step entry restated with the two RED gates; the lakes' ceiling entry with option D; the stands entry 🟩. Checks (release, one job at a time): `cargo fmt --all --check`; `cargo test --release -p vd-terrain` (259 + the pins), `-p vd-bins --lib` (85); `home_artifact_pin` green (the digest unchanged); `cargo clippy --workspace --all-targets -D warnings` clean. HR5: the full `cargo llvm-cov --branch -p vd-recipe -p vd-terrain` run (after `llvm-cov clean`) read 113 real misses, 2 of them on touched lines — the new test's two assert-message lines — cured by hoisting the two values; a targeted `llvm-cov` run of the new and the two edited tests then reads 0 line and 0 branch misses in them. The full gate was NOT re-run after that cure (expected 111, UNMEASURED).
- 2026-09-25 — two surveys (read-only): `docs/investigation/2026-09-25/terrain_models_and_crates_survey.md` (the owner: "ok not to apply any open sourced solutions" — no library adopted; the cross-host solve identity found UNMEASURED) and `shoreline_papers_survey.md` (the coast and lake laws as bench gates; the LOD-continuity methods against the design's findings; §6 the bench's rules, lines and deciding number).
- 2026-09-25 — step 2b's pictures (§8b): the four stands as at step 2; two NEW stands show faults hidden until step 2 (the second pocket's floor: regular bump rows and a straight wall; the high lake from 1 000 km: stripes, not one water surface); the lake depths measured (`artifact_diff depth`): 35.7 % of the lake area under 10 m, the largest lake a 75 m median — the thin-sheet reading refuted; the far-rung cause owed to the shoreline bench.
- 2026-09-25 — ruling B9: the lake ceiling kept RED and judged after step 4; the flat directions cured before R2; step 2b committed (generator 21, artifact 9).
- 2026-09-25 — step 4 slice 0: the shoreline BENCH built and run (§8c; the census and 50 panels in `docs/investigation/2026-09-25/`); N1 steady at rungs 0–9 and nearly wall-free, O1 a W16 breach, every rule red at the far swaps, the washboard (D8) found as the main cause of the stripes and the bump rows; NOT committed.
- 2026-09-26 — ruling B10: the bench committed; N2 (one more bench round) for the shore; the washboard's two cures (seeded Rho8, D∞) measured before R2 and FIRST; then N2, then both built, then the flight of all stands against both references.
- 2026-09-26 — the WASHBOARD BENCH (§8d): the copy of the solve proven exact; Rho8 no help, D∞ better valleys (1.205 → 1.116) and cone error, neither touches the washboard; a stage trace finds its cause in the DEPOSIT (one-node lines along the flat's paths from pass 1); the level basin fill removes the ridges (1 004 m → 21 m) but floods whole flat plains; NOT committed.
- 2026-09-26 — ruling B11: the washboard is the deposit's; a sloped basin fill with a published slope law, measured first; D∞ adopted with it in one world change; the washboard bench committed.
- 2026-09-26 — the sloped fill (Paola's fans) measured: the skip bit keeps 99.6 % of the fans; the pocket floor clean; the ground's facing halved; but giant flat lakes stay (45 340 nodes, 5.1 %) and the pictures barely change; two model faults found (rain-cut against runoff-fans; 11.9 km-deep pockets); NOT committed.
- 2026-09-26 — ruling B12: the basins parked until after R2 (R2 decides the cut's water and measures D∞); the shore round N2 next; the fan measurement committed.
- 2026-09-26 — the shore round N2 (§8e; `shoreline_bench_n2_census.txt`, 50 panels; NOT committed): the lift measured (571.8 m at share one); N2 = N1's side + a fade per octave (every nearby water, a distance that cannot jump) + a 30 m band + the side hold (relaxed by the sea's presence); the deciding number passes (1.40 px); seven other forms refuted and kept or recorded as controls; two new readings (FINE-SLOPE-NEAR-SHORE, RAISE-OVER-RAW) and the band's trade measured against N2 with no band; DEFERRED: three shoreline entries 🟨, six new (narrow water at a far rung, the lift, the walking-scale octaves under a metre, the filled troughs, the band over deep water, the band's lake shrink).
- 2026-09-26 — ruling B13: N2 is the shore; the 30 m band kept; the filled troughs accepted until R2 and R4; build N2 (step 4), then fly all stands against both references; the round committed.
- 2026-09-26 — step 4's BUILD DESIGN written by workflow `wf_b476b3a6-7c8` (four maps, a design, three adversarial reviews, 29 findings answered): `docs/investigation/2026-09-26/n2_build_design.md` — the near rungs buildable with no new data; the far rungs need the shore band (Q1, SL6); slices S0–S5; twelve owner questions. S0 items 1–3 MEASURED (§10 of it): the band and the lake levels 0.77 MB in all; the far fold's derivation about 3 s on two workers for the home planet (or 0.64 MB shipped); the reach law C_smooth 0.7723 / C_ridged 0.9107 holds every N2 verdict (the deciding number 1.459 px); the pocket variants change nothing here and variant (iii) is refuted. NOT committed.
- 2026-09-26 — ruling B14 on those numbers: the shore band ships (SL6 yes); the reach is a law and the spectrum's conflict is registered; the far fold's counts ship too (0.64 MB, no empty far globe); the pocket exemption kept.
- 2026-09-26 — step 4's S0 items 4–6 MEASURED (§8f; the build design §10): the one naming rule moves no line at rungs 8–13; the far pyramid and the shore band exact at rungs 13–18; two far defects of N2 found with measured cures (the wet tie, the lone column; named choices, the owner's word owed); N2's far lake edges flicker more than today's; N2 seamless at the busiest coastal cube edge where today's rule draws a 290 m cliff; one coastal cube corner; the band's size corrected to 0.631 MB and the far counts' to 1.100 MB (node squares).
- 2026-09-26 — ruling B15: cure the far lake flicker on the bench BEFORE S1 (the one naming rule waits); the wet tie and the lone hold join N2 (the bench's defaults, with B14's reach law and pocket variant); B14's corrected sizes stand; Q4–Q6, Q8–Q10, Q12 accepted.
- 2026-09-26 — three far folds measured against the flicker (the build design §10: the tent, the tent where mixed, no lone column); ruling B16: none taken — NO flicker and NO shape change between rungs at all; find the best solution before S1.
- 2026-09-27 — B16's design written (`far_water_seamless_design.md`, workflow `wf_34d04e10-b3b`): design D, the rung-free skin with the lid; the renderer's water-band rebind defect verified in the code; next slice K0 (the skin bench) before S1.
- 2026-09-27 — slice K0 (the skin bench) measured (§8f; the design note §9): every judged line green in the design's form once the shader chooses its level by the Vulkan rule; the GL rule needs quarter-cell windows (Q9, new); the rim (88° at twice the margin, 89° at four times), the memory of the client's own chunk set (17–79 MB), the lid (today's far land's Lambert steps 4–21 %; Q3 turns to yes) and W10's block lines (15 % of the coast against 6 % by chance) measured; NOT committed.
- 2026-09-27 — ruling B17: the skin's shader chooses its own level (Q9); the rim sized at 86.4° and judged in flight (Q8); Q1–Q7 open for discussion; K0 committed.
- 2026-09-27 — LID-RELIEF measured (the lid keeps every dry column's ground and today's relief within 1–3 %; where rungs 14–15 differ it is today's rule that moves a dry column near a lake); ruling B18: the lid and its dry word, R2 now, the hand-over, slice 0b retired, the ramp 0.5 s, the far look (Q1); next R1.
- 2026-09-27 — slice R1 built and measured (§8f; the design note §10): the band table (R1a), the sheet's own box (R1b), the arrival ramp (R1c); arrival pops past 3 levels 1 040 → 78; the water-decision pops left for R2; the walk leg's band gap found failing at HEAD too (registered); NOT committed.
- 2026-09-27 — the walk's band gap measured and cured (DEFERRED "THE WALK'S BAND GOES INCOMPLETE AGAIN" and the three entries after it): the world's first solves (the home planet 205 s, the far planets 77/162/382 s) landed during the moving-eye gate's legs, so the walk flew the unsolved ground and its gap was a far planet 0.02 px wide built again; the gate now waits for the window's artifacts, solves the home planet itself and stands on the solved ground (the owner: near the equator, the star 35° up — the sun's equator stand is ocean and the day side of the equator has no land); the gateway's artifact serve got one budget a beat per client, a re-drive after a shed send, and forgets what the client forgets when a realm leaves its picture; MEASURED: the walk and the 1.4 m/s leg 0 gap frames on the solved ground, the second client whole after 45.3 s; the full gate then showed a planted hull standing rolled about 127° at the solved stand (a berth stated no facing), so its turn fell into the ground; BERTHS NOW STATE A FACING (the owner: "Berths get a facing"; an optional stored field, the attitude a hull is parked in) and the gate parks each hull upright in its pilot's attitude; a child seen from outside is still drawn in its parent's axes (registered); R1 committed `ba72d01`; the full moving-eye gate passes on every leg; committed as one change (the owner: one commit when the full gate passes).
- 2026-09-27 — ruling B19 (the owner's answers of the day, among them SL6 YES for the window frame's parts): the far planets' blink cured — each window frame part names its number and its tick's count (minor 35) and the gateway draws a tick only whole; the stand moved to the circle where the star stands 15° up; MEASURED: the full moving-eye gate PASSES on the 15° stand (the walk 0 gap frames, before 203; each far planet served once to each session, before 21 times; 2 late parts held, 0 ticks lost). NOT COMMITTED (the full coverage gate owed).
- 2026-09-27 — rulings B20 and B21: the owner's first look in the window; MEASURED a 208 m wall on the coast (the shore law lifts a LAND-word column whose ground stands 417 m under the sea by a quarter of that depth, beside a SEA-word column held down by the same; the fine surface is 35 m under the sea on both sides); the terrain's core share is half; THE ARC IS PAUSED: no new terrain rules, N2 parked, the ONE-VOLUME MODEL designed first (workflow `wf_a9730eb2-4b9`, `docs/investigation/2026-09-27/one_volume_design.md`).
- 2026-09-28 — the one-volume design written (`docs/investigation/2026-09-27/one_volume_design.md`, two workflow runs: three designs, three reviews, 29 + second-round findings answered; performance budgets, the no-seam mechanisms and gates, the full laws table); ruling B22: THE NEW ORDER — (1) the old water and shore rules OFF (no water drawn), (2) speed with no world change (60 fps at full screen), (3) the ground with biomes, (4) the one-volume water fill (option (b)), (5) the edit system; this file's steps 3–7 now run inside (3) and (4).
- 2026-09-28 — ruling B22 step 1 BUILT (generator 22; NOT committed): the old water and shore rules are OFF — the client draws no water sheet and cuts no sea floor, and the shore law leaves the column with its inputs (the side word, the column's water, the stencil hold, the coast bit's beach); the cell charter states no sea, so no cell is water; the column is the plain ground at every rung and the dry sea floor shows; the shard ships no coast mask and no pyramid water words; the solve, the artifact (digest unchanged, key generation 21, no re-solve) and its stored water data stand for the fill; the shore and sheet benches and `lake_census`'s rung-swap gates are deleted; the identity's measured half re-recorded (`0xb6f9_2217_376b_80de`), the golden fields unchanged; the items of §6 and §7 that name the shore law now describe code that is gone (DEFERRED "THE OLD WATER AND SHORE RULES ARE OFF").
- 2026-09-28 — ruling B23: NO CAPS (§4: every band is a reading, never a stop; the clamps and ceilings inside the operators are listed by the ground step's design and go, or their law replaces them), THE THIRD REFERENCE FRAME (§9), and FULLY GENERATED laws judged on the home planet and on other real bodies (a planet, a moon); B22 step 1 committed as `ba2496b`; the owner flew the dry world with a re-rated test hull ("All works great (rungs and flying)").
- 2026-09-28 — ruling B22 step 2 (SPEED) in progress, NOT committed (DEFERRED "THE SPEED STEP"): the descent on a builder, the stamp's heavy half only while a dev tool reads, the re-request that leaves the queue alone, the sealed hollows drawn as rock (the owner's cave question: 167 M → 81 M triangles on foot; the walk 23.7 → 37.3 frames a second headless; graphics memory 4.9 → 2.5–2.9 GB). MEASURED on the full-screen window: its frame time moves in whole 120 Hz steps (25.0 / 33.3 / 41.7 ms), and four times the draws cost nothing measurable with the looks off — the draw batches are not the lever; the four looks cost about 20 ms of the on-foot frame. The GPU's own clock (second design, two passes of its own) PROVED headless, then in the window: on foot at full screen the GPU works 32.25 ms a frame — the raymarched sky 9.7, MSAA 4× 10.5, bloom 4.6, shadows 4.2 (overlapping; 19 ms together), the ground and the rest 13.27 ms, the draws about 1.6 ms. The owner stopped the draw batches ("Clock, then the looks").
- 2026-09-29 — THE TEMPORAL PATH DESIGNED (not built; the owner: probably not right away): `docs/investigation/2026-09-28/temporal_path_design.md` — a smaller drawn picture rebuilt over frames (our own reconstruction on FSR 2.2's structure), motion for every drawn thing, MSAA retired only after the owner's edge look; decisions D1–D4 asked. The speed slice's checks pass (lints in every feature set, tests, vd-client coverage 100 %); the owner's flight and word owed before the commit.
- 2026-09-29 — ruling B24: BUILD THE TEMPORAL PATH (D1 yes; D2–D4 as the design recommends: T0 measure → T1 motion → T2 the first picture at the sizes that ship → T3 the one geometry pass after the edge look). T0 starts.
- 2026-09-29 — the speed slice FLOWN by the owner ("All worked") and committed; the axes report measured (on foot the axes hold; the hull's rows drop a child's orientation — DEFERRED D-MOVE-2, owed); T0 of the temporal path next.
- 2026-09-29 — T0 of the temporal path IN PROGRESS, not committed (DEFERRED "THE SPEED STEP", the T0 block): the six meters built, reviewed and cured (vd-client-harness, 216 tests, coverage 100 %); the picture census flight and its control (MEASURED: the census reads its control on the hill and seam stands, and route G3 makes 0 holes on all nine stands, so T1 may use it; the picture gate's false settle found and cured); the per-pass GPU clock (headless: the sum within the span); a DEFECT FOUND AND CURED: the window's GPU clock was stale (no device poll), so seven of the morning's baseline readings rest on 1–4 real readings each; the owner approved a 21-mode window session (T0's M-1 to M-4 and the baseline again), which waits for a quiet machine.
- 2026-09-29 — T0's window session flown TWICE: the first on a stale GPU clock (cured: a slot resolved three frames after its frame); the second fresh in every mode, but from 16:10 the window was hidden and another GPU client put gaps between our passes, so only five modes are clean (default 30.9 ms, MSAA off 21.9, the lookup air 15.1 / 22.4, the shadow read off 27.9; per pass: the ground 13.0 → 8.4 ms at half size, the air 7.6 → 1.95) and the rerun is owed at the owner's quiet time (DEFERRED, the T0 block). The owner's horizon question MEASURED: yesterday's and today's binaries draw the same picture at the stand, and the band under the sky is drawn land 150–400 km away in the air's haze. T1 (the motion) WRITTEN and unit-green, not flown: the rule, the band table's last frame and step, the prepass's motion (three clip numbers), one entity at the marker's handover, the motion sentinel and its readback, the probe's moving mark, the motion census and truth judges with their controls.
- 2026-09-29 — T0's window RERUN flown CLEAN (the owner away; 24 modes, a reference between them): the scale ladder 22.2 / 17.0 / 15.5 / 12.7 / 10.5 ms (fit 9.4 + 13.0·s²), W 0.1 ms, V ≈ 0.7 ms (not proven: a restart moves the span by up to 1.4 ms), the light probe at 64 px about −2 ms; FOUND: the GPU span over-reads when frames overlap (bloom off: 55 ms span at a 32 ms frame), and by the frame interval the window holds 60 frames a second at 0.75, with the client's CPU the limit below 0.5 (DEFERRED, the T0 block).
- 2026-09-29 — T1 (THE MOTION) BUILT AND FLOWN, not committed: the census flights green on all nine stands (0 holes, 0 surface pixels without motion) with both controls red; G-MOTION-TRUTH per pair on the walk (0.015 px at 99.9 %), a turn (0.037), 240 m/s (0.006) and 528 m/s (0.001), and its control (the engine's own formula) red at 240 m/s (up to 8.7 px on chunks entering the view); FOUND AND CURED: every headless capture was ONE FRAME LATE (the copier ran before the frame's passes; proven on 30 turning pairs); the arrival tag now carries every chunk's spawn clock; the picture unchanged (an A/B of the two builds at the owner's stand); HR5 100 %. The pictures gate stays red as registered (stale since 8c).
- 2026-09-29 — T1 committed (cafdd95). T2 (THE RECONSTRUCTION AND ITS UP-SCALE) BUILT, not committed, not yet in a window (DEFERRED, the T2 block): our reconstruction on FSR 2.2's structure behind `VD_TEMPORAL=1` — the jitter (its sign FOUND WRONG and cured; a test on the engine's own projection now holds it), the filter's narrowing by the scale, the depth test (last frame's depth rebuilt), the reactive mask, the sky's rotation step, the sharpen (`VD_SHARPEN`), and the points pass (the stars and the sun after the reconstruction; today's star sprite drawn EXACTLY: 0.98–1.03 per star against today's, where a plain draw was 8 % bright on the faint band); the capture on the same path (the display grows by 1/s; the probe on the picture's path). THE FIRST GATE, headless: 0.30 ns a display pixel, about 2.2 ms at full screen (the gate 2.5 ms). The moving-eye gate flown under the switch at one and at one half: green, G-RESET 0 on the player's path (the boarding and the scene swaps keep the history), the motion truth at the frames' jitter 0.008–0.038 px; the capture writes the render picture before the history and each frame's jitter for the gates. FOUND: the air's two transmittances differ by 5–8 % (the stars' light; D6), and the sharpen adds 6–8 % to a star (D7). Owed: the gates' pass rules and controls on the path, the window's reading, and the owner's look (D5 the edge, D6 the sky's points, D7 the sharpen).
- 2026-09-30 — T2 in the owner's window for the first time (the switch on, the hull berthed beside the stand). Three defects the owner saw, cured: (1) FLASHES on the edges between dark and bright ground — the up-scale's filter now follows FSR 2.2's own rule (the radial Lanczos-2 on the biased distance, the de-ringing clamp to the 3×3 range, the earned weight, the count capped by the motion; the owner: "Nice, better."); (2) the sun's disc stood about a thousand times too bright (the points pass lacked the camera's exposure); (3) TWO BLACK CIRCLES in the sun — a negative sky share (the history's Catmull-Rom undershoot at the home star's edge) — the share is now clamped to 0..1. Then ruling B25 (the owner low over the dry sea floor: the haze vanished) — MEASURED: the air's ground sphere stood at the datum, 3 591 m under the solve's sea, and an eye under it lost all haze under its own level; the coast's air was 61 % (the blue) and 3 % (the haze) of the charter's words; the haze's two words were swapped. BUILT: the air rests on the sea, reaches every ground (the march from the true eye and a pixel's sky ray through the air under the sea, ended only at the floor; the molecules by the pressure law under the sea, the haze held), the shadow at the sea's horizon, the haze scatters 0.9. VERIFIED: the new gate G-AIR-UNDER (`just air-under`) green on both paths (the eye 2 019 m under the sea's sphere: the step at its level 0.8 and 0.9 levels against 4.0 elsewhere); HR5 100 % on `vd-client` and `vd-client-harness`; the picture gate's paint held (ground 0.998, hill 0.958 against 0.95) and it stopped at the seam stand's registered rung check, as before. OWED: the moving-eye flight on the new air, and the owner's look (the haze over land is about 33 times what it was, and pale).
- 2026-09-30 — B25 and T2's first build committed (273e47f). T2's GATES, BATCH 1 (DEFERRED, the T2 block): G-ALPHA and G-RESET asserted on every leg (green at one and at one half); the pop detector reads the display picture too, judges the silhouettes as a band in both frames and leaves out ground a near crest hid (the depth test's own rule), and a PROPOSED seam rule (1 % of a border's pixels plus one a pair past the floor) holds on every passing leg. MEASURED: the design's known pop (a rung's chunks land whole) shows NO visible pop at the flight's stands (the legs, and a new LANDING reading at the pilot's login) — the owner's decision on the control is asked. ★ FOUND by the landing: THE LOGIN'S STREAM-IN POPS — for the first ten seconds of a login the ground comes in broken strips and blocks, and a dune 3.3 km off appears in one frame where a hole showed the land behind it (both pictures; cause not yet measured); the flight is red as registered on the landing. Also found: 50–100 single dark pixels a frame on the ground 1–2.5 km off in the render picture on foot (the display picture hides them). The converged still (`vdctl still`) built, not yet run.
- 2026-09-30 (evening) — THE LOGIN'S STREAM-IN, CAUSE AND CURE (the owner: "Cause and cure now"; DEFERRED, the T2 block): MEASURED — every rung's ring covers only its own band of distance, so at a login the ground under a finer ring is a hole until that ring lands, and each landing fills its hole in one frame (two landings in three at every rung 0–8). BUILT — the stand-in (`vd_client::stand_in`): while a ladder lands from nothing, a chunk is asked for only over drawn ground, and the coarser chunk over it stands in first. MEASURED after: no hole and no block at the login, rungs 1–3 clean, the walk's band whole; what stays is a RISE — a stand-in stands sunk by its rung's sink, so the near ground first stands low and rises in steps (one border a login breaks the seam law). The owner's known pop (a one-frame red flash at landing) BUILT and read on both pictures. The seam law's rule to be set as the player sees it (the owner's word).
- 2026-09-30 (night) — THE OWN-HEIGHT STAND-IN BUILT (the owner: "Own height"): a stand-in stands unsunk where nothing finer covers it; a finer chunk grows out of its surface; when all the finer ground over it has arrived it sinks away over half a second and is released. MEASURED on every leg: the walk's band whole, the legs unchanged (the display picture at most one pixel past the floor), the other gates green; the LOGIN's widest display step 10 levels where it was 52–58, with no hole and no sunk ground. What stays: while the detail grows in, the near ground's shade moves 2–7 levels a frame over 0.5°–2° patches; the owner's word on the rule as the player sees it, and on a cold landing's ramp, is asked.
- 2026-10-01 — RULING B26 (the owner from orbit: "Can we not increse dencity below the sea level?"): under the sea level every term of the air holds its sea-level value; MEASURED the dry basins stay pale (0–5 levels less from 7 800 km), since a 7 km basin holds about the whole column's air at the sea-level density — the cure is the water fill (B22 step 4). Also seen from orbit, not yet measured: straight coasts about 1 000 km long meeting at sharp angles (in the ground's shape, not a rung border). THE EYE'S RULE (the owner: "Patches by eye"; DEFERRED, the T2 block) BUILT AS A READING: a change of the display picture judged by its size on the eye and its contrast against Blackwell's thresholds (Crumey's fit), a pop being a jump that holds (each pair now records four frames), read between the samples and under the engine's screen dither, beyond the eight-bit rounding. MEASURED on a four-frame flight: pops the eye sees in 1 of 30 steps at 240 m/s (two pixels, level 1.15), none at 528 m/s, in the turn or on the walk; the landing 11 of 33. Found on the way: a crack on the walk that shows one dark pixel for one frame, and at 1.4 m/s the drawn eye moving in 4–7 cm steps with frames between where it stands still (the fast legs move every frame; the window's look not yet measured). The rule waits for the owner's ruling before it becomes the gate's law.
- 2026-10-01 (later) — RULING B27 (the owner: "Yes, as it stands"; "1,2 first please, then rest of T2 gates"): the eye's rule is the flight gate's seam law. THE WALK'S STEPPING EYE, cured: the shard walked a player once per input (20 a second on a 50 Hz shard), so the eye stood still between inputs and jumped 7 cm; now the walker holds its stick and steps every tick (the pilot's rule) — MEASURED 0 repeated frames in 90 (12 before); the walk now reaches its configured speed. THE WALK'S "CRACK", cured: the dark specks on the far dunes were ground under the sea's sphere whose sun test took the root of a negative number (32-bit rounding at the planet's radius) and lost its sunlight — fixed in the vendored engine (its seventh change); MEASURED 541 specks in 8 frames before, 0 after. The known-pop control was deleted from the renderer (the owner: no test seams inside the game).
- 2026-10-01 (later still) — RULING B28 ("Cure it now", "Wait for the solve", "Find the amplifier"). THE TILE REACH, cured: the shard named an occupant's tiles from the eye's height over the planet's RADIUS, the client's ladder reads it over the SOLVED ground, and a cube's edge holds nodes about a fifth shorter than the mean the tile square was sized by — at the picture gate's seam stand (the eye 3 283 m over the dry sea floor) the client's chunks waited for 8 tiles never sent, and a 3 km step with sky in it stood as long as the pilot stood there. Now the shard reads the ground its artifact holds, the gateway serves the whole tile ring, and the square counts the nodes' own chords; MEASURED with the client's own descent at that eye: 0 tiles missing (16 named, 11 read). THE PICTURE GATE ON THE SOLVED GROUND: in a new world the planet's first solve lands 227 s after boot, so four of the gate's five stands showed the recipe's ground; now the gate solves the planet itself, stands on dry land along each stand's circle, and waits for every artifact — the new pictures go to the owner before any freeze.
- 2026-10-01 (evening) — B28 continued. THE GEOMORPH ON THE SOLVED GROUND: at the first solved ground stand 2.8 % of the ground's vertices took their morph target from the field (the gate allows 1 %); with every part held the client's own build gives 0.21 %, so the LANDING'S ORDER left them (a chunk built while a tile its parents read was missing kept a flat morph). Now a chunk waits for its parents' tiles too; MEASURED in the live flight: 0.23 %. G-STARS, THE CENSUS'S METHOD (four cures in the harness, none in the game): a blob splits at its peaks, a crowded star (another within 9 px) and a place within 9 px of the overlay are no checks, and only a frame whose view leaves its partner's picture is refused for looking away. Re-read on the kept dusk frames: still 128 of 128 stars present, turning 923 of 923 clear stars (before, 771 of 7 229 checks read lost, every one the census's own method: merged blobs, crowded stars, the overlay's edge); the light −2.1 % still and −3.7 % turning, so G-STARS fails on the light alone — the owner's D6. HR5 for the change: the gateway, the client and the harness crates at 100 %; the terrain crate shows 52 older misses (none on today's lines), registered.
- 2026-10-01 (late) — B28 item 3, THE AMPLIFIER FOUND: the temporal path's history moves its colour toward the middle of the new frame's colour range along a straight line (the clip); on a slope of brightness that move can carry two nearly equal colours apart, and at 1/64 of new light a frame nothing pulls them back fast enough, so a difference grows about 177-fold until the range itself bounds it. The 16-bit store's rounding feeds it every frame: MEASURED by a replay of the shader on the captured frames, two worlds 1e-5 apart end 4–7 levels apart (the flight: ground 4, hill 7); with a min/max clamp into the same range they end within 1 level, at no memory price. The cure (the clamp, or a 32-bit history) is the owner's choice. The moving-eye flight on the cures: no pop the eye sees on any leg; the landing 198 pops (395 before).
- 2026-10-01 (evening) — B29: the solved pictures ACCEPTED and frozen (every stand, the default path). THE AMPLIFIER'S CURE, the owner's "most robust and production ready": FSR 2.2's own history rectification (a clamp into the colour box cut to the samples' range; the 16-bit history kept); MEASURED in two flights under the temporal path, every stand within one level (the hill 7 → 1, the ground 4 → 1). The owner's look in a window is asked next.
- 2026-10-01 (night) — B29's LOOK GIVEN in the window (scale 1.0 "Good"; flying test hulls at 0.67 "All good!"). Found by the
  owner in that flight: THE WAVES (at speed, late chunks rise over the arrival ramp; the first item of the terrain step,
  DEFERRED). RULING B30: one commit now; the timing readings with Docker stopped; G-GHOST and the V switch's crossing move to
  T4. G-CROSSING AT THE BOARDING, MEASURED: the swap frame changes the whole picture (20.1 levels at the mean against 2.1
  beside it), with no restart of the history; the cause is owed (the flight again with its frames kept).
- 2026-10-01 (late night) — B30's commit made (40e94f5). G-CROSSING AT THE BOARDING, CAUSE AND CURE: the planet's window
  rows dropped each child's attitude (`pose_of_row` wrote the identity), so the planet's picture drew the parked hull in
  the planet's own axes; at the swap the hull's box turned to its berth's facing in one frame (the projection through the
  frame's camera traces the tinted wedge exactly). Now the row carries the book's orientation; MEASURED the swap pair
  0.031 levels (20.1 before). Under it, one frame later and present before: the ground's sky light rises (+0.007 linear,
  bluish, 4.6 levels on the ground), cause owed; and the cure's flight read one 2-pixel pop at the picture's last row
  on the hull leg (level 1.02).
- 2026-10-02 — THE BOARDING'S THREE SEAMS CURED (the owner: "Cure both now"): (1) the planet's window rows carry each
  child's attitude (the hull's box no longer turns at the swap); (2) every drawn row reads the camera's own moment (the
  hull's box no longer vanishes for one frame when a new level lands between two loads; a test fails on the old load);
  (3) THE GROUND ON FOOT HAD NO SKY LIGHT: the vendored sky table marched a world ray from an atmosphere point, right only
  where the world's +Y is the local up (the hull's picture), so the planet's own picture lit its ground by the sun alone
  (MEASURED: 94.615 levels with the sky light on and at nought). Cured as the vendored eighth change; the ground now
  takes the sky's light everywhere on foot (+2.7 levels at the boarding's ground), so the solved references need the
  owner's look again. The default path aliases on the hull leg (15–24 pops of 30 before and after the cures).
- 2026-10-02 (later) — THE NEW LOOK ON FOOT, MEASURED: the picture gate passes on every stand with the sky's light (its ball
  rule now splits the red ball's sky-lit shade from its sunlit side by brightness); the ground moves (+2.9, +6.2, +12.8) levels
  at the ground stand, about (+2.8, +6.4, +14) in the cave and at the seam, (+2.1, +3.9, +7.0) at the hill and (+3.0, +1.3,
  +1.4) at dusk; the sky and the high stands do not move. Side by side in `docs/investigation/2026-10-02/sky_light/`. The
  owner's look is owed before the references freeze again.
- 2026-10-02 (late) — RULING B32: the owner looked in the window ("It looks great!!! freeze and commit please!"); the solved
  references are frozen again on the ground under the sky's light (every stand, the default path). Next, on the owner's
  question ("will we continue to making terrain believable?"): close T2 (its readings-only items proposed to move to T4),
  then the terrain step's discussion, its first item the waves in flight.
- 2026-10-02 (afternoon) — RULING B34: T2 CLOSES (D5 "Looks amazing", D6 "Looks amazing!" for today's star sprite after
  the reconstruction; the full-screen frame 23.1 ms and G-NO-STALL MEASURED RED, moved to T4 with a clean reading first;
  the window crash on a quick shrink cured — the reconstruction's frame decision now reads this frame's render size;
  THE WAVES WAIT for the proper terrain). RULING B35, THE GROUND STEP'S PLAN: the reference pictures set the QUALITY, not
  a list of things (seven qualities everywhere, at every height, on every body); a CATALOGUE of every kind of country the
  body's facts call for, each family priced first; stands chosen by a rule on the home planet and two more bodies; the
  order phase 0 ONE DESIGN WITH REVIEWS → the shape's foundations (this file's step 2c and the small hills' average) →
  R2 (step 3) → R3 (step 6's valleys) → the processes → biomes and materials (8e) → the cover → the light (the far
  shadows join, amending B6.5) → G-LOOK (step 7) → the waves → the water fill → ONE WEATHER STEP → the edit system; the
  clouds, the rain on screen and the forest come BEFORE the freeze (amends T1 and T4); a realm calculates and draws
  itself (SL3). This file's §8 step 4 (the shoreline) belongs to the water fill (B22 step 4); step 5 (G-GRID on the R2
  field) stays in the ground step, after R2.
- 2026-10-02 (evening) — B35's PHASE 0 DESIGN WRITTEN: `docs/investigation/2026-10-02/ground_step_design.md` (workflow
  `wf_883767e3-3f5`: four angles, one synthesis, three adversarial reviews with 70 findings — 5 blockers, 31 majors,
  34 minors, all answered — and a final pass; read-only, no world change). It holds the seven qualities as checks, the
  stands rule, the catalogue K1–K18 with prices, the layers and who calculates and draws each product (SL3), the SL6
  asks A1–A14, the phases 0–7 and the light phase, the caps list (52 rows), the frame split, the weather step's
  interfaces, and 18 owner questions (Q3, Q7, Q16, Q17 and Q18 would amend T5, B16/B8, B5, SL1 clause 3 and B6 item 4;
  Q10 asks the owner to name the average machine). This file's §8 plan stands until the owner rules on the design.
- 2026-10-02 (evening, later) — RULING B36, the design's first five answers: the seasonal circulation allowed (T5 amended);
  the first visit only by law (no exception to B16); the target machine is the owner's current Mac; the art discussed when
  its time comes (the forest bench waits); the planet's sun (Q17) open; the other thirteen questions asked again.
- 2026-10-02 (night) — B36 completed for phases 0 and 1: Q17 (a) (the orbit stated once, the planet evaluates its own sun,
  a fenced exception to SL1 clause 3); Q1 yes (rule M, rule S, the zero-mean gate, no ridged centring); Q2 yes (Earth, Moon
  and Mars data as the measure, outside the repository); Q16 yes (the stands pinned once in phase 0; G-ICE on Earth's real
  data, amending B5 item 1). Q4, Q5, Q6 and Q8 are asked when phase 1 ends; the rest at their phases.
- 2026-10-02 (night, later) — PHASE 0 STEP 1 DONE (DEFERRED D-TERRAIN-10): the stands rule ran on generator 22 and pinned
  104 stands on the home planet, its moon and the desert world (the third body by the rule with the owner's scale
  condition, ruling B36 item 9); MEASURED: no hills class exists at 8.2 km nodes (R2 resolves hills); the census in
  `docs/investigation/2026-10-02/phase0_stands_census.txt`. Next: the "before" record on every pinned stand.
- 2026-10-02 (night, last) — PHASE 0 STEP 4, THE FIRST EARTH READING (M0-4; the owner's "Earth first"; DEFERRED
  D-TERRAIN-10): NOAA NCEI's ETOPO 2022 read on the home planet's own 8.2 km grid by one relief rule and one sea rule
  (the data outside the repository). MEASURED: Earth holds no hills at 8.2 km either (the scale, not the world); away
  from its closed basins the home planet holds one fifth of Earth's mountains (0.47 % of the land against 2.39 %) and
  about half of Earth's relief (the 90th percentile 258 m against 550 m), and a tenth of its land is exactly flat; its
  land stands high (61 % over 1 000 m against 21 % for Earth without Antarctica) over an ocean twice as deep (−6.9 km
  against −3.7 km). The cause of the low mountains is UNMEASURED (the design's caps, §6 rows 1–3, or the uplift against
  the erosion). The census `docs/investigation/2026-10-02/phase0_earth_relief.txt`; the relief rule is now one copy in
  `crates/bins/src/stands.rs`, and the stands rule's output did not change.
- 2026-10-02 (night, after the Earth reading) — THE CAUSE OF THE LOW MOUNTAINS MEASURED (the owner's "Find the cause";
  DEFERRED D-TERRAIN-10; `crates/bins/examples/relief_cause.rs`, its artifact matching the release pin; the census
  `docs/investigation/2026-10-02/phase0_relief_cause.txt`): NO cap binds (the freeboard factor 1.317 inside its range,
  the land's uplift clamp at 0 nodes). THE BELTS BARELY RISE: the largest uplift over the age is 769 m, because a belt's
  room is the relief less the planet's TALLEST platform (2 323 m), a row the design's caps list missed (now row 53).
  THE EROSION TURNS THE BELTS INTO LOWLANDS: it removes 8.4 times their uplift over the system's whole five billion
  years, and they end 478 m over the sea with no mountains. A weaker erosion (a bench input) brings the 8.2 km numbers
  near Earth's, but from crater rims and plate steps, so the lever is the landscape's TIME and the belts' LAW. ALSO
  FOUND: the rebound lifts whole 131 km blocks by one value, leaving straight grid steps (74 m at a block's edge
  against 46 m inside; the control 0.96). The cures (the belts' law, the landscape's time, a smooth rebound) wait for
  the owner's word on where they go. The land readings are now one copy in `crates/bins/src/stands.rs` (the Earth
  instrument's output did not change).
- 2026-10-02 (night, last) — RULING B37: the belts' law and the landscape's time are designed now (phase 0, with benches
  and Earth's numbers as the reference) and built in phase 2's macro change before the first 1 km bake; the smooth
  rebound goes with the flat directions in phase 1; the belts' room is a cap (caps-list row 53). One commit, no push.
- 2026-10-02 (night, after B37) — THE BELTS' DESIGN DRAFTED AND REVIEWED (ruling B37;
  `docs/investigation/2026-10-02/belts_and_time_design.md`): a research pass (published laws, Earth's numbers), a draft,
  and two adversarial reviews (31 findings) found the cure larger than two laws: the height clamp and the two uplift
  clamps would cut the new belts first (so they must go in the same change); at the 8.2 km grid today's erosion law makes
  cliffs at Earth's uplift rates and Earth's steepness bound erases the mountains, while a relief law measured on Earth
  at 10 km exists (Montgomery & Brandon 2002); the high land comes from the platforms' uncalibrated crust scatter (plate
  platforms up to 4.9 km apart), not the belts; the world already has one plate speed and one ocean-floor clock (the
  craters' law), which the belts must read. Revision 2 lists eleven owner decisions and one bench (a copy of the macro
  solve, every item switchable in the copy only). B12's "11.9 km pockets" are the height clamp's floor.
- 2026-10-02 (night) — RULING B38: one bench (a copy of the macro solve, every item switchable in the copy only); the
  binding rules unbroken; a new physical law only where it adds realism and only the right one; no caps and no
  artificial changes (Earth's numbers are readings, never a tuning target).
- 2026-10-02 (night, the bench) — THE BELTS' BENCH RUNS (ruling B38; `examples/belts_bench.rs` on the ONE copy of the
  macro solve, moved into `crates/bins/src/solve_copy.rs` — its controls GREEN: the pinned artifact bit for bit, 0
  heights and 0 lake levels off `solve_full`). MEASURED (`docs/investigation/2026-10-02/phase0_belts_bench.txt`):
  today's limits flatten the influx belts at the clamp (every belt node at 4 605 m); with the limits as laws the belts
  pile to the peak law's cap (Earth's uplift rates against today's weak erosion), and a per-node collapse cannot settle
  the mass (the belt must widen); the world's plate speed is half its own calibration (ridges open at 21 mm/yr against
  Earth's 53); and ★ TODAY'S SOLVE IS NOT CONVERGED IN TIME: at 40 / 80 / 160 even passes the same laws give mountains
  0.47 / 0.11 / 0.02 % and land over 1 000 m 63 / 55 / 43 % — the world's relief is partly a numerical error of 40 long
  passes, and accurate integration grades it nearly flat.
- 2026-10-03 — RULING B39: the world converges in time — a binding gate (the readings at N and 2N passes agree within a
  stated tolerance), built with the new laws in phase 2; the slower first solve accepted. One commit, no push.
- 2026-10-03 — RULING B40: the belt widens under a force balance (its mean height stops near 5 km for Earth's numbers,
  the extra rock widens it; peaks keep the strength law; amends B37 item 1); a plate's mean speed is Earth's 50 mm/yr
  (the constant corrected to its own meaning; the craters and the belts read the one speed). Found with it: the widening
  gives sane belts only once the erosion constant has its calibration (F49), because today's erosion leaves most of the
  influx in place.
- 2026-10-03 — B40 IN THE BENCH: the corrected plate speed gives the ridges Earth's measured production (2.70 km²/yr
  against 2.7 ± 0.2; turnover 225 Myr); the force balance settles, but with today's erosion the plateaus grow to
  continent size (half-widths 1 600–3 500 km, 30 million km² at their ceilings). The erosion constant's calibration
  (F49) is next; its published calibration is being researched.
- 2026-10-03 — THE EROSION LAW'S CALIBRATION RESEARCHED (F49; the design §11): today's `n = 1` law is contradicted by every
  global compilation (median `n` 2.2–2.4), makes relief depend on the grid at `m/n = ½`, and its cited constant belongs
  to `m = 0.4`; the options are one joint calibration with `n > 1` (Adams et al. 2020) for the channels, the 10 km relief
  law (Montgomery & Brandon 2002) for each node's inner relief, or threshold-and-flood incision once floods exist. For the
  owner.
- 2026-10-03 — THE OWNER'S NEXT BENCH STEP (F49): bench the channels on one joint calibration with `n > 1` (Adams et
  al. 2020) and each node's inner relief on the 10 km law (Montgomery & Brandon 2002), with Earth read the same way; the
  decision comes with those numbers. The B40 bench work committed.
- 2026-10-03 — F2 AND F3 BENCHED (runs 6 and 7): the joint law raises relief modestly and does not hold the belts; the
  10 km inner-relief law reaches Earth's top percentile in the belts on a short last pass (Earth's own `Rz` measured on
  ETOPO: 69 / 562 / 1 377 m); neither 40-pass axis converges; the plateaus stay continent-sized under every erosion law,
  because the bench keeps all of a collision's crust — the crust's partition and the collision's duration are the
  missing laws.
- 2026-10-03 — THE OWNER'S NEXT STEP: research and bench the two missing belt laws (the share of a collision's incoming
  crust that goes down into the mantle or out sideways, checked in its source; how a collision slows and stops), then
  the convergence passes (B39), then the erosion-law decision with converged numbers. The F2/F3 bench work committed.
- 2026-10-03 — RUN 8, THE CURRENT LAW SET'S CONVERGENCE: with the joint law the mountains and the typical relief nearly
  settle on the even axis (3.6–4.1 % at 40 / 80 / 160 passes), but the land's height still falls per doubling and the two
  axes settle toward different answers (the geometric axis 20 %: its first passes stay ~390 Myr long and old craters
  escape erosion). The gate needs short passes everywhere: a mixed axis of about 200–250 passes (~8 minutes a solve).
- 2026-10-03 — RUN 9, THE MIXED AXIS (214 passes, 0.5 Myr at the present up to 25 Myr): today's laws 0.75 % mountains
  (relief 69 / 229 / 675 m); the current best set 16.2 % (202 / 1 274 / 2 905 m), its inner relief Earth's kind (1.2 % of
  the land over 1 000 m, none over 1 500 m), and its plateaus still continent-sized (24.8 million km² at a median 5.5 km).
  THE MASS-BUDGET RESEARCH recorded (the belts' design §12): India kept about 19 of its 38 km of crust (Replumaz et al.
  2010; the whole collision about half, Ingalls et al. 2016); the collision slows as `e^(−t/45 Myr)` (Clark 2012, Tibet).
  Both laws built as switches in the bench copy (P2, S2); run 10 benches them with the gate's twice-as-fine axis.
- 2026-10-03 — RUN 10, THE TWO BELT LAWS BENCHED (P2 the crust above India's decoupling level stays, Replumaz et al.
  2010; S2 the collision slows as `e^(−t/45 Myr)`, Clark 2012): together they cut the collisions' rock to a fifth and the
  plateau land by almost half (24.8 → 13.8 million km²), the mountains barely (16.2 → 14.1 %). THE ANDEAN MARGINS ARE
  NOW 81 % OF THE BELTS' ROCK (one share on every margin). THE GATE (B39) FAILS ON THE LAND'S HEIGHT: 214 → 414 passes
  move the mountains by 0.3–1.0 point but the land over 1 000 m by 8–10 points under both erosion laws; the cause is owed
  before the erosion-law decision (F49). Craters: 42 % of the land within one diameter of one.
- 2026-10-03 — RULING B41: the gate's cause first (where a finer step erodes more), the Andean margins' law researched
  beside it; the erosion law (F49) waits; proper laws, never Earth — an Earth place only fixes a constant a law cannot
  compute yet (India's decoupling depth, Tibet's slowing time, until a heat law per body); the owner's word owed on
  that answer before the two belt laws are recorded as adopted. Runs 8–10 and the two law switches committed.
- 2026-10-03 — THE GATE'S CAUSE, MEASURED (ruling B41 item 1; the belts' design §14; the census's runs 11–13): the
  copy's pass ledger shows the rivers' cut is the term that moves; the ice is not the cause; the sweep's own step is not
  (eight sweeps a pass on one routing move the cut 5 %); THE NUMBER OF ROUTINGS IS (two sweeps a pass with the drains
  found again between them give the twice-as-fine axis's numbers within 1 %). Today's laws: 1 / 2 / 4 routings a pass
  cut 588 / 802 / 991 × 10¹⁵ m³ and leave 35.7 / 21.0 / 8.4 % of the land (away from closed basins) over 1 000 m — the
  converged laws grade the planet flat, as ruling B39 said. Found on the way: the ice's cut stops at the ice's own
  thickness each call (a cap standing in for a law), the ice's cut is never rebounded, and the rebound runs every five
  passes, not by time. THE ANDEAN RESEARCH (the design §13): no published rate law (Lallemand's line is a sign rule, with
  a sign error in the design's §12 form); the megathrust's force law fits Earth's margins but needs three facts the
  world does not have; no window law (the slab's entry into the lower mantle).
- 2026-10-03 — RULING B42: the routing's mechanism first (split each pass's cut: drains changed, lakes drained, flats
  with a new outlet); the three defects cured in the bench copy (the ice's thickness cap, the ice's cut missing from the
  rebound, the rebound by pass count); the Andean margins parked (today's share a registered interim). The history does
  not settle even at 8 routings a pass (run 13): at 1 Gyr the land over 1 km reads 64.9 / 57.7 / 48.9 / 39.3 % at 1 / 2
  / 4 / 8 routings. Runs 11–13 and the pass ledger committed.
- 2026-10-03 — THE MECHANISM FOUND AND CURED IN THE COPY (ruling B42 item 1; the belts' design §14; runs 14–15): the
  sweep's base rule (`vd_terrain::solve::MacroSolve::routing_base`) reads a receiver as a LAKE wherever its flood level
  stands over its ground — true of every node the sweep has just cut, because the routing set its flood level to its old
  ground — so the implicit sweep cuts toward the receivers' heights at the routing and a lowered node's news climbs one
  node per routing. THE CURE (`+base`): a receiver is a lake only where the routing found one. MEASURED: the routing
  now converges at first order; with a correct sweep today's laws grade the planet FLAT (relief under 10 m); the full
  law set with the solve's own erosion drowns the old plains (land 6.8 % of the globe), with the joint law it keeps them
  (land 17.5–19 %, the land over 1 000 m 20–21 % against Earth's 20.8 %, the mountains 15 % against Earth's 2.4 %), and
  its gate nearly passes (214 → 414 passes: mountains 15.2 → 14.6 %, land over 1 000 m 19.9 → 21.1 %).
- 2026-10-03 — RULING B43: the base cure goes into the game's solve in phase 2 with the new laws (never alone); F49
  RULED — the joint law (Adams et al. 2020) is phase 2's erosion; next the three defect cures on the cured base, then
  how Earth's old continents keep their height. Runs 14–15 and the cure committed.
- 2026-10-03 — THE DEFECT CURES MEASURED AND RULING B44 (runs 16–17; the belts' design §14): the stepped ice first read
  every bed it had just cut as water (the stale-flood rule again) and chopped its glaciers — fixed in the copy; uncapped
  it cuts 4.8 against 3.5 × 10¹⁵ m³, deepens the deepest valleys, keeps the gate, and goes into phase 2; the rebound's
  spacing has NOT converged (the land over 1 000 m ~20 / 25.6 / 28.8 % at 125 / 25 / 12.5 Myr); next the old-plains
  research with the rebound's convergence measured beside it.
- 2026-10-03 — THE REBOUND'S SPACING CONVERGES (run 19; ruling B44 item 2): with the exact rebound (the solve's own floors
  four times, −0.125 m a node per rebound), the rebound after each of K sweeps reads the land over 1 000 m 26.4 / 29.1 /
  28.7 / 28.9 / 30.0 % at 25 / 12.5 / 6.25 / 3.1 / 1.6 Myr — settled from 12.5 Myr; the gate passes with a matched
  rebound (214 and 414 passes: 29.09 / 29.06 %). The converged world: land over 1 000 m ~29 %, mountains ~19–20 % (Earth
  20.8 % and 2.39 %).
- 2026-10-03 — THE OLD PLAINS RESEARCHED (ruling B44 item 2; the belts' design §15): Earth's old plains stand at a mean of
  485 m (median 349 m; 17 % of the globe); the home planet's at 105–114 m before its belts rise. They do not erode too fast
  (0.2–0.8 m/Myr against cratons' 2–20); they are low because NOTHING RAISES THEM AGAIN for 4.8 Gyr — 30 % of Earth's
  continental area was last raised under 0.35 Ga ago, 54 % under 0.75 Ga (Artemieva 2006). The strongest law the world
  can state: ruling B37's LANDSCAPE'S TIME (each plate's plains erode only since its ground was last raised; with Earth's
  ages, ARITH 477–581 m); its full form, a generated plate history.
- 2026-10-03 — RULING B45: the exact rebound (no floors, ≤ 12.5 Myr) goes into phase 2; the landscape's time (B37) is
  benched next, its raise times from a reworking law calibrated on Earth's continental ages (Artemieva 2006). Runs 18–19
  and both research records committed.
- 2026-10-04 — THE LANDSCAPE'S TIME BENCHED (ruling B45 item 2; runs 20–21; the belts' design §15): the old plains rise
  from 310 m (median 93 m) to 586–680 m (median 392–467 m) against Earth's 485 m (349 m); the mountains fall from 19.9 to
  11.6 % (Earth 2.39 %); the land turns to tablelands (66–69 % against Earth's 45.5 %). THE GATE FAILS BY THE LAKES:
  1 → 2 routings a pass move the land over 1 000 m 28.7 → 32.8 %, all in the nodes held by a lake (a lake's level is set at
  a routing and fixed while the sweeps cut around it).
- 2026-10-04 — RULING B46: the landscape's time goes into phase 2 with the lakes' cure; next cure the lakes (a lake's level
  follows its outlet inside the sweep), then the gate again. Runs 20–21 committed.
- 2026-10-04 — THE LAKES' CURE MEASURED (ruling B46 item 2; run 22): a lake's level follows its outlet inside the sweep;
  the routing dependence is gone (1 / 2 / 4 routings: the land over 1 000 m 27.8 / 27.3 / 26.5 %, the old plains 564 /
  554 / 553 m) and THE GATE PASSES for the whole law set within about 2 points and 5 % (the 414-pass axis 29.1 %, 584 m).
  The converged world: land over 1 000 m ~27–29 % (Earth 20.8 %), mountains ~11–13 % (Earth 2.39 %), old plains ~553–584 m
  (Earth 485 m), plains / tablelands ~21 / 67 % (Earth 52 / 45.5 %).
- 2026-10-04 — RULING B47: the lakes' cure goes into phase 2; THE GATE'S TOLERANCE stated (every share within 2 points,
  every height within 10 %, at N and 2N passes and twice the routings) — the current law set passes; next THE MOUNTAINS
  (11–13 % against Earth's 2.39 %). Run 22 committed.
- 2026-10-04 — THE MOUNTAINS BY CAUSE (ruling B47 item 3; run 23; the Earth instrument's run 4 with CRUST 2.0): the old
  plains now match Earth's (516 / 318 m against 485 / 349 m; ~1 % mountains); the craters are minor (398 stamped, 1.2 % of
  the mountains — the earlier 43 % "near a crater" counted erased craters); THE BELTS AND THEIR PLATEAUS CARRY 88 % OF THE
  MOUNTAINS — they cover about Earth's share of the land (17.7 % against 16 %) but are 49–68 % mountains against Earth's
  orogens' 8–12 % and stand 1–1.8 km higher.
- 2026-10-04 — RULING B48: research the belts' shape (why Earth's orogens at 8 km are ~12 % mountains and 1.8 km high),
  then bench the laws found. Run 23, Earth's crust-type split and the corrected crater readout committed.
- 2026-10-04 — THE BELTS' SHAPE RESEARCHED AND THEIR SLOPES MEASURED (ruling B48; the belts' design §17; run 24): Earth's
  young belts read a median steepest slope of 3.2 % at 8 km (mountains only in one narrow steep band a flank; Tibet's
  interior 96.5 % tablelands); the home belts read 7.7–10.8 % — about 3.4 times steeper in every height band. The joint
  law's steady state explains it (a node draining its own 67 km² under ~1 mm/yr of uplift stands near 10 %): the bump lifts
  the whole belt at once, and the plateaus are cut by rivers that reach the sea. Candidate laws: the critical taper, the
  brittle–ductile plateau, self-similar wedge growth (Roe et al. 2008), arid inward drainage, the flexural foreland, the
  megathrust-force ceiling (Dielforder & Hampel 2021).
- 2026-10-04 — RULING B49: bench the belt as a critical wedge with a plateau (Roe et al. 2008; Davis, Suppe & Dahlen 1983's
  taper calibrated on Taiwan) and read where the plateaus' rivers end. Run 24 and the belts' shape research committed.
- 2026-10-04 — THE BELT AS A CRITICAL WEDGE BENCHED (ruling B49; run 25): the mountains fall 11.7 → 6.2 % (5.4 % at 414
  passes; Earth 2.39 %), the ramps near Earth's (collision belts 20–30 % mountains, Andean 13–16 %), the gate passes
  (mountains −0.8 points, land over 1 000 m +0.2). The plateaus are the largest cause left (63–65 % of the mountains):
  their surface is each node's platform plus the force height, so they copy the platform's tilt and ~90 % of their land
  drains to the sea; Earth's plateaus are level (the lower crust flows) and dry ones drain inward.
- 2026-10-04 — RULING B50: the critical wedge goes into phase 2's belts' law; next a level plateau (one level along its
  margin, the lower crust's flow) and whether dry plateaus' lakes close under the solve's own water budget. Run 25
  committed.
- 2026-10-04 — A LEVEL PLATEAU AND THE WATER'S OWN PATHS BENCHED (ruling B50 item 2; runs 26–28; the belts' design §17):
  the level plateau takes the mountains 6.20 → 5.45 % (5.24 % at 414 passes; the gate passes; the plateau's mountains
  41 → 33 %). The joint law reads the RAIN (Adams et al. 2020: `Q = A·R`), so the budget's runoff is not its water (the
  old plains would stand at 1.1–1.2 km). The law's own rain on the water's own paths (closed lakes end their rivers, the
  lakes the budget's, a closed basin keeps its rock and fills from its floor) changes the mountains little (5.80 %, 5.56 %
  at 414; the plateaus drain inward 13 → 24 %): inward drainage does NOT follow from the lake law on the wedge's smooth
  plateaus (Earth's are contractional basins). It raises the old plains (median 288 → 356 m, Earth 349 m; mean 465 →
  593 m, Earth 485 m) and widens the closed basins reaching under the sea (2.7 → 7–8 % of the land). FOUND: 87 % of the
  plateau land stands on Andean margins (8.8 % of the land, about half the mountains left; Earth's central Andes' plateau
  ≈ 0.44 %) — the registered Andean interim, whose return waited for the gate's convergence.
- 2026-10-04 — RULING B51: the level plateau and the water's own paths (the law's own rain on the area that truly drains to
  a node, the budget's lakes in the passes, a closed basin keeps its rock) go into phase 2; next the Andean margins' law
  (research, then bench). Runs 26–30 committed.
- 2026-10-04 — RULING B52: THE BUILDING STARTS NOW — the "before" record on the pinned stands, then phase 1 (the flat
  directions, the smooth rebound), then phase 2's macro change with every ruled law in integer form; the Andean margins'
  law researched beside the build (a read-only agent), joining phase 2 as one change.
- 2026-10-04 — THE "BEFORE" RECORD (B52 item 1; `docs/investigation/2026-10-04/before_record_gen22.txt`): generator 22's
  numbers headless — the lake census, the grid's cone, the drainage shape on the pinned stands; the class stands are the
  stands census of 2026-10-02 (the same world). PHASE 1 BUILT (generator 23, ARTIFACT_KEY_GENERATION 23; the census
  `docs/investigation/2026-10-04/phase1_census.txt`): (a) a dry flat steps down Barnes' two fields as one potential
  (the flats 1.470 → 1.187 alone; the same across a spilling lake REFUSED: the walk 20.18°, T9 red); (b) the smooth
  rebound (the block steps 1.62 → 0.98, control 0.96). Together: G-LAKE-WALK 8.48° GREEN; the flats 1.312, the lakes
  1.646 RED; the lake share 5.08 %; G-AGE 0.766 RED (fresh hollows under today's 8 large rebounds, the last uneroded —
  read again with phase 2's cadence); the artifact pin, the sea (3 593 m, 78.08 %), the golden fields and the identity
  word re-recorded. The Andean research written (the belts' design §18): no complete law from the world's facts.
  The checks: the terrain crate's tests and lint green; the workspace suite's seven reds are the committed tree's own
  (measured on 7b756dd apart); phase 1's new code adds no coverage miss (the 52 older ones stand, ruling B29's open
  word); the pictures in report-only mode (`docs/investigation/2026-10-04/phase1_pictures/`: the same places, small
  shading changes; the frozen references wait for the owner's word); the stands rule keeps every body's classes.
- 2026-10-04 — RULING B53 (the owner on phase 1's pictures: "I didn't see the mountain region … build in the phase 2 …
  then look at the end result"): phase 2 is built next, one look at the end result with stands that hold a mountain region.
  PHASE 2's MACRO CHANGE BUILT (generator 24, ARTIFACT_KEY_GENERATION 24; NOT committed; the census
  `docs/investigation/2026-10-04/phase2_census.txt`): every ruled law in the game's own solve (the mixed axis, the joint
  law with the cured base and the lakes' cure, the stepped ice, the exact rebound, the landscape's time, the craters at
  their own age, the critical wedges with P2, S2 and one level a pair at the corrected plate speed, the water's own paths,
  the limits as law). FOUND AND CURED on the way: the peak law read a dry body's height over the lowest integer (a silent
  wrap in a release build; now over the body's datum, B25 item 1). The bench's copy RE-BASED on the game (its control =
  the game's solve bit for bit: the home moon's test, and the home planet's pin MATCHES); each ruled law taken out once
  (the water's own paths, the landscape's time, the craters' own age, the wedge). MEASURED: the game against the bench's
  ruled case within the tolerance (land 24.16 % of the globe, mountains 5.33 %, land over 1 000 m 30.49 %, the old plains
  611 / 361 m); the pin, the sea (3 483 m, 75.84 %), the golden fields and the identity word re-recorded. ★ THE GATE
  (B39) FAILS AT 214 PASSES: the plains / tablelands move 5.7 / 4.9 points and the old plains' median 13 % at 414 passes —
  the bench's own fine runs were outside too (2.9 / 2.8 points); the axis the gate needs is measured next. ★ THE BAND
  (the belts' design L0): the solved field passes the band on the home planet (−9 862 .. +12 019 m against ±9 246 m) and
  the moon (−20 540 .. +14 776 m against ±12 385 m) — two cures for the owner. THE PICTURES for the owner's look (headless,
  three bodies, the stands by a stated rule: the largest collision wedge, Andean plateau, mountain region, old plains and
  coast under a low and a high star; a near view 1.5 km up and a 150 km view; generator 22 beside 24). FOUND BY THEM:
  skirt walls and cracks on steep far skylines (a renderer seam the taller ranges expose; cause UNMEASURED).
- 2026-10-05 — THE GATE'S CAUSE MEASURED (census §gate; DEFERRED D-TERRAIN-10): the sweeps converge, the routing interval does not, the water's own paths carry it; A DEFECT CURED IN THE GAME'S SOLVE — the level fill dropped every volume over a closed hollow's spill (17 % of all the rock the rivers cut); now a hollow full of rock passes the rest on by the water's own rule and every hollow that does not spill is a rock body, the rock kept exactly (tests; the dug bowl chosen by the budget's own verdict). With it the heights agree from 414 to 814 passes; the plains' share carries its own noise (2.6 points at one resolution: the chaos test), from the young plateaus' dissection (plate 10, raised 223 Myr ago); a candidate (a lake passes its rain in the share of its water that leaves it) had no effect. THE BAND's walls and cracks measured on the pictures' probe (the summits over the box's band top). The owner's word owed (B47's tolerance on a noisy reading; the band's cure). Not committed; the pins wait for the final world (generator 25).
- 2026-10-05 — RULINGS B54–B55 (the gate: the cure first, then a noise rule, 214 passes until then; THE BAND FROM THE ARTIFACT'S HEAD, SL6 yes) — B55 BUILT, not committed: the shard reads the macro field's drawn range (every stencil with the spline's overshoot) and ships it in the head (wire minor 36, the floor 36); every host sizes its ladder from it and reads the drawn ground's range for the reach, the casters, the air's floor and the shadow switch. MEASURED on the pictures: the mountain stand's walls, cracks and lids are gone, the reach 480.8 → 582 km; the moon whole on its moved floor. Next: the coverage run; B55 item 2's planet-wide measurement (`fold_steps`, `far_cull`); then B54's cure.
- 2026-10-05 — B55 ITEM 2 MEASURED (headless, the cured solve; DEFERRED's band bullet): THE FOLD STEPS — at every fold of the home planet the surface at both rungs through the shipped reader; the 9 → 10 fold stands over its stated step (1 620 m) at 0.0089 % of the planet, by at most 2.14 times (4.3 px at its 704 km switch distance, 1.2 px at the 99.9th percentile; a crossfade slide, not a one-frame jump); the far folds under 0.2 px. THE FAR CULL — the client's own descent beside a brute-force skyline from the sixteen home stands of the look: NO visible sample dropped. Per-tile ranges not needed for the cull; for the rare 9 → 10 slide the owner's call (B55 item 3).
- 2026-10-05 — THE REST PASSES EACH HOLLOW ONCE (a defect in the same day's cure, found by the belts' bench: a chaos run of B54's first candidate spun 90 minutes in the deposit's work list — the disassembly of the hot loop is the deposit's walk and level fill — because a full hollow's side whose water's way runs back into the hollow itself sent the rest round that side for ever; a test of that loop and one of a two-hollow loop hang on the old rule, MEASURED with a 120 s limit). THE CURE'S FIRST FORM was WRONG and is gone: it refused every way that ended in a hollow full of rock, and MEASURED on the home planet (414 passes) it refused 81 085 ways and DROPPED 1.15 × 10¹⁶ m³ of rock — a full hollow is no dead end, it passes the rock on. THE RULE NOW: the rest passes on at once along its whole way — into the sea, into a closed hollow not yet full of rock (which keeps it), or THROUGH a hollow already full of rock (which passes it on by its own way); only a way back to a hollow this rest already passed, an inland end and a ring of receivers are refused and counted, so the cascade ends by construction and no rock is dropped where a way exists. B54's first candidate (the routing's receivers on open land) is a DIAGNOSTIC only, never a cure: it restores the routing's older flat rule (nearest drain, ties by index) over phase 1's two fields; its first run gave the plains 30.56 % against 35.04 % (the water's paths, 414 passes) and 30.37 % (814 passes). Running on the rule now: the water's paths at 414 and 814 passes, each with its chaos twin (is the noise numerical?).
- 2026-10-05 — B54's QUESTION ANSWERED (the census's gate section item 14; six runs on the rule of the rest passing each hollow once, the water's paths at 214 / 414 / 814 passes, each with its chaos twin; no way refused and no rock lost in any): THE SENSITIVITY IS NOT NUMERICAL — the twins' spread on the plains share is 1.4 / 1.6 / 5.0 points and on plate 10's mean 2 / 6 / 13 % as the axis fines, the laws' own on the young plateau (plate 10, raised 223 Myr ago); the older plates move about 1 % at 414 and 814. THE GATE UNDER THE NOISE RULE (the tolerance the larger of B47's and the reading's own twin spread; the axes by their pairs' means): 214 → 414 FAILS on the heights beyond their noise (land over 1 km −3.0 points, the old plains' mean −11 % and median −16.5 %, plate 5 −24 %); 414 → 814 PASSES on every reading (every share within 0.4 points, every height within 4.5 %). So the solve's own axis is 414 passes (B39); its first solve about 1.6 times as long (the bench: 1 083 s against 1 741 s). The owner's word on the price owed before the pins move to generator 25.
- 2026-10-05 — RULING B56 BUILT (the owner: "414 steps"), NOT COMMITTED: GENERATOR_VERSION 25 and ARTIFACT_KEY_GENERATION 25 (the rock kept exactly, the rest passing each hollow once; the mixed axis twice as fine — 414 passes, the last 0.25 Myr, the longest 12.5 Myr, the climate every 20 passes; B55's band). THE PINS RE-RECORDED by one solve (`golden_z_record`, 1 998 s): the home artifact's digest [0x81c0_d090_3ce0_129b, 0xb29e_978b_3db0_1040], the identity's measured word 0xf182_f5ca_7c79_b497, the sea 3 487 m, the ocean 75.88 % (7 588); THE RELEASE PIN GATE PASSES (`just artifact-pin`, 2 023 s); the cluster's shard solved the home planet to the SAME digest (2 093 s, beside other solves; SL10's no-drift between the shard and the recorder) and the moon to ee086b71dc8215f4:a886023c2e2ebf7b. Tests: the terrain crate's 273 and the bins crate's 112 pass (the worker test's hang guard widened from 60 to 600 s: the moon's whole solve takes about 73 s in a debug build on the new axis). OWED: the process gates' first-solve deadline (`pixel::SOLVE_DEADLINE`, 900 s, sized for 205–382 s solves — phase 2 already passed it) re-sized from the measured generator-25 solves; the bench's control on the home planet; the coverage on the final code; the census and the pictures; the owner's look.
- 2026-10-06 — GENERATOR 25 CHECKED AND SHOWN (headless, no window): THE BENCH'S CONTROL MATCHES the release pin (the copy with every law is the game's solve on the 414-pass axis; its readings equal the gate's 414-pass run line for line, so the census's generator-25 table is measured — `docs/investigation/2026-10-04/phase2_census.txt`, top); THE GATES' FIRST-SOLVE DEADLINE re-sized 900 → 9 000 s from the measured 4 174 s of the desert world (a fresh fixture now waits over an hour: the lawful remedy is the owner's, DEFERRED). THE PICTURES: the 32 pinned stands (the home planet 16, the moon 2, the desert world 14) at generator 25 beside generator 22, each body holding its own new artifact; the eye's height over the drawn ground read from each capture: the ground under the fixed eyes ROSE by up to 12.5 km where the belts and plateaus now stand (the desert world's wedge 8.6 km, its Andean plateau 9.9 km), the moon did not move, and two generator-22 eyes stood under the ground. SEEN: a mountain range on the desert world's skyline that generator 22 did not have; the near views of the home planet still dominated by the dune-like noise under the 8 km grid (B6's root, R2 and R3 next in B35's order); the views from 150 km up mostly haze. The owner's page: https://claude.ai/artifact/WHrf6cBnXNC49tod37cCMp. OWED: THE OWNER'S LOOK (B53); the coverage on the final code (running).
- 2026-10-06 — RULING B57 ("Yes, proceed"): the look at phases 1 and 2 given; R2 next, ITS SLICE 0 FIRST. R2 SLICE 0's FIRST MEASUREMENTS (the erosion bench `bins/examples/erosion_bench.rs`, new switches only in the bench: `--artifact`, `--aim`, `--gates-only`, `--hillshade`, `--r2`, `--r2-dinf`, `--r2-rho8`, `--r2-cone`; the generator-25 artifact from the file; the owner's page https://claude.ai/artifact/LnTGvq541tsrib68TvFGyd): R1's loop, THE CONTROL, fails on today's world (its per-tile calibration degenerates; Hack n 0.29 → 0.30 on the belt tile). THE FIRST CANDIDATE — the game's own joint law at 1 024 m (`E = K·Q·S^2.2`, Q the rain over the true catchment, implicit outlets first, the macro's talus, the mean hold), no caps, no fitted number, 200 steps of 50 000 years — PASSES HACK'S LAW on the belt tile (n 0.29 → 0.52 with D8, 0.50 with D∞, 0.52 with Rho8; c 1.6–1.8) but is NOT STEADY (2T moves 29–33 % of the cut against the design's 5 %; Δt/2 moves 6–12 %). G-GRID-OP's CONE (a smooth 3 000 m cone, no grid in it): D8 runs the water down the grid's rays (lean 52 %, none 22 %), D∞ gathers an eight-armed star (its dispersion: water spreads between the rays and gathers on them), RHO8 (one seeded receiver of the D∞ facet, the method phase 1 uses on the macro flats) cuts valleys at every angle (24 %). THE MACRO GROUND OF GENERATOR 25 CARRIES THE GRID'S MARK on every pinned tile (straight trunks with 45° side valleys, coasts stepping along the node rows, the belt tile's regular bands), and the 1 km level keeps each node's mean, so it cannot remove it — the R2 design's open "D8 decision" (its G-GRID row) and B11's isotropic routing for the macro passes, parked with the basins by B12. THE OWNER'S WORD is asked: cure the macro routing first, or continue R2 on today's ground.
- 2026-10-06 — RULING B58 (the owner: remove "the strait or 45 percent angled rivers (or staicased)"): the macro routing's grid lean is cured first. BUILT IN THE GAME, UNCOMMITTED, UNDER MEASUREMENT: the budget's descent (`lakes::descent_over`, the water tree's rule on open ground and on dry bodies) takes, on sloping ground, the lower neighbour that the ground's own downhill bearing reaches by Rho8's seeded split (phase 1's `downhill` over the heights and `step_along`), the steepest lower neighbour only where none lies ahead; the flats keep Barnes' potential. The 273 terrain tests pass. THE BEFORE (generator 25, a new reader `bins/examples/river_lean.rs` over the shipped receivers, the top 5 % of the land's discharge, 8-step axes): 95 090 river walks, 32.7 % of their axes within 5° of a lattice line (none 22.2 %), 55.5 % of the steps repeat the step before; the census's G-GRID valleys FLATNESS 1.151 (generator 24). THE AFTER: the candidate solve and its readings, then the shaded relief of the pinned tiles beside generator 25's.
- 2026-10-06 — B58 MEASURED (headless; new readers only in the bench tools — `bins/examples/river_lean.rs`, `art_dump.rs`, `plate_dump.rs`, `band_history.rs`, `coast_bench.rs`; the bench copies `bins/src/land_copy.rs` (THE CONTROL: with no candidate it rebuilds the game's initial land row for row, MATCHES) and `solve_copy::solve_copy_watched` (a watch that only reads; the history's final digest equals the candidate's artifact file, THE SAME SOLVE)). THE AFTER of the descent's Rho8 (the candidate solve, generator 25's number): 95 090 river walks, 22.5 % of their axes within 5° of a lattice line (32.7 % before; none 22.2 %), 42.1 % of the steps repeat the step before (55.5 %); the shaded relief of the pinned tiles shows the dry ground's 45° side valleys gone. ★ WHAT THE ROUTING DOES NOT REMOVE, MEASURED: (1) THE BELT TILE'S EAST-WEST BANDS are straight trunks with combs of side valleys that ALREADY STAND 167 Myr ago, before its Andean window (124 Myr ago) opens; the rising plateau keeps them (antecedent rivers). ★ THE ROOT: 87.0 % of the initial land's nodes stand on an EXACT FLAT — deep in a continent the crust share is exactly one, so the Airy height is one number for the whole plate (plate 5 5 952.8 m over 23.5 % of the land; plate 1, under the belt tile, 3 489.1 m over the whole tile). The first rivers on such a flat follow the flats' rule, whose two distances are SUMMED LATTICE STEPS (eight-sided contours, so the potential falls along rows and diagonals in whole sectors), and every later pass keeps their lines. (2) THE STEPPED COASTS are the PLATE-BOUNDARY coasts: after the solve 4.8 % of the coast nodes lie within 1.5 nodes of a boundary, and there the land drops a median 1 334 m to the sea node beside it (p90 4 049 m) against 22 m inside a plate; the drawn coastline faces a row or a column 33.4 % (none 11.1 %; inside a plate 13.4 %; 31.2 % before the descent's cure). The initial land holds them already (its plates' different heights meet in a step one node wide: the drop 8 977 m median). A NEW READING (the contour on a lattice line AND over 10° off the coast's own local line): the initial land's boundary coasts 21.9 % STEPPED against 0.4 % inside a plate; THE CELL'S MEAN of the plate terms (each node the mean of its K × K sub-cells, no new law) 8.4 % at K = 8; A DIAGNOSTIC BLEND of the two plates' characters over ±20 / ±40 / ±80 km (no law behind its width) 4.2 / 3.2 / 1.4 % — a coast is smooth only where its margin is several nodes wide, which needs the margins' own law (the design's K8 and K6). THE FIRST NETWORK, MEASURED (the copy's history at passes 0–360 on the belt tile): plate 1's ground starts to erode 1 392 Myr ago (pass 288; its raise time by the reworking law) from the exact flat; in passes 289–292 dozens of parallel straight rivers form along the rows and the diagonals, running west from ground the rebound and the uplift raise smoothly in the east; by pass 320 (992 Myr ago) the strongest of them are the trunks that stand today. THE TIE-BREAKING DIAGNOSTIC (never a candidate, ruling B38 item 4; `belts_bench phase2+scatter2`, every first height moved by up to ±2 sixteenths by its own hash; 1 810 s, 0 ways refused, no rock lost): the planet's rivers 21.5 % on a lattice line (the candidate 22.5 %), straight runs of 6+ steps from 7.0 % of the river nodes (8.0 %; generator 25 21.4 %), of 10+ steps 1.83 % (2.46 %; 10.46 %); ON THE BELT TILE the network moves (the plateau's drainage is sensitive, as B54 measured) but straight east-west trunks with combs remain — 12 cm cannot steer water on a smooth ramp falling metres a node. ★ SO THE CAUSE IS THE SOLVE'S SMOOTH GROUND, NOT ONLY ITS EXACT FLATS: the first land holds no relief between the 8 km node and the affinity noise's shortest wave (375 km); the first rivers run straight down its flats and smooth ramps, Rho8 keeps a bearing near a node row on that row for tens of nodes, and the river's own valley then locks the line. THE LAWS RESEARCHED (a read-only agent, `docs/investigation/2026-10-06/platform_margin_research.md`): NO published law gives a platform's relief when its erosion starts; the best-founded choice is a NAMED within-plate crust-thickness scatter (σ/t̄ ≈ 0.09, correlation length ≈ 365 km, the agent's own reading of CRUST1.0's stable continents) through the model's own isostasy — the agent proposed the flexural form, which hides crust changes shorter than a few hundred kilometres from the surface, so the bench compares the forms; landscape models break a flat first surface with a small field, which the ±12 cm diagnostic showed too weak here; the MARGINS: rifted by the necking instability (Fletcher & Hallet 1983 as Chenin et al. 2018 apply it: W ≈ ½(1+ε)·(3–4)·H_s, 14–83 km), Andean by the coast over the interface–Moho crossing (Ruff & Tichelaar 1996: x ≈ (z_M − d_T)/tan δ, δ = 23 ± 8°, Heuret et al. 2011), transform measured only (~50 km); the boundaries' planform has no law (Morgan 1968 for transforms only). A SIDE READING: the per-plate crust scatter [0.7, 1.4] (19 % spread, no source in the code) is about 5.6 times Earth's stable continents' (3.4 %), and drives the steps between continental plates.
- 2026-10-06 — RULING B59's BENCH ROUND MEASURED (headless; the bench's land copy `bins/src/land_copy.rs` — THE CONTROL with no candidate MATCHES the game's initial land row for row — and the solve copy, every run from a frozen binary; the owner's page, section 7). THE CANDIDATES: each node's cell mean over 8 × 8 sub-cells; THE MARGINS BY KIND on the side of a boundary whose column stands higher (MEASURED: a plate's offset sign alone left cliffs of 46° at the 99th percentile where a plate's offset sits under the crust threshold), the crust share and scatter ramping linearly from the other plate's at the boundary over the kind's width — Andean `(z_M − d_T)/tan 23°` ≈ 94 km, rifted `½(1+ε)·3.5·H_s` with H_s the model's decoupling level ≈ 42 km, transform 50 km; THE SOURCED SPREAD (each plate's rank read on σ 3.4 %); THE FIRST RELIEF (a) a crust-thickness field (σ 9.4 %, an exponential covariance of 365 km) through the land's Airy isostasy, (b) its root buoyancy through the solve's own flexural rebound, (c) a surface relief with β = 2.09 sized to 131 m at 110 km. THE FIRST LAND: exact flats 87 % → 0 % with any relief; boundary coasts' slope 34.7° → 3.3° on average, 13° at the 99th percentile (Earth 3–4.2°, at most 14°); the stepped coastline near boundaries 19.6 → 3.4 %; continental plates meet in steps of 1 939 → 10 m. THE SOLVED WORLDS (414 passes; no rock lost in any): rivers on a grid line — Rho8 alone 22.5 %, margins + spread 23.1 %, (a) 19.2 %, (b) 23.3 %, (c) 19.4 % (none 22.2 %); straight runs of 82 km+ from 2.5 / 3.6 / 1.0 / 4.0 / 1.1 % of the river nodes; THE OLD PLAINS' RELIEF off the belts at 110 / 1 200 km 245 / 803 (Rho8 alone), 163 / 250, 190 / 425, 141 / 228, 175 / 269 m (Earth's stable continents 131 / 328 m, a check); land 21.1 / 24.6 / 19.8 / 19.3 % and mountains 8.1 / 3.3 / 4.5 / 6.9 % for margins + spread / (a) / (b) / (c). THE GATE (414 → 828 passes): (a) passes every share and the relief, misses plate 5's and plate 13's means at −10.7 %; the others fail the 99th-percentile relief (−11 to −14 %) and plate 13 (−10 to −17 %); the noise rule's twins owed for the chosen form. THE PICTURES: on the Andean plateau (a) removes the bands; (c) keeps some; (b) keeps straight trunks; with no relief the platform drains in bands again. THE ANDEAN COAST IN THE SOLVE: the wedge rose from the trench and drew the step again, so the margins now place the wedge's coast at the law's crossing (`land_copy::andean_coast`) and give the trench an inner wall mirroring its outer wall — the east coast then draws one smooth line (near-boundary slopes 6.5 → 3.0°). ★ A SECOND CLIFF FOUND: the same tile's south coast lies 200–345 km INSIDE plate 1, where the first land is a smooth slope (~400 m a node), yet after the solve the upper slope stands ~4 km higher, filled to just over the sea, and ends in a cliff ~3.5 km tall; today's world has it too. Its cause is not found yet (the next measurement).
- 2026-10-06 — RULING B60 (the owner chose (c), the older landscape's relief, over the recommended (a)). THE OWNER ASKED whether (c) floods the plains: in the first (c) run the bench added the relief AFTER the freeboard law had solved the continents' thickness, so the law never saw it — a DEFECT IN THE BENCH, measured: (c) kept 18.4 % land (its plains stand 76 % land at 50 m, its mountains stand 15 % land) against 24.8 % for (a), whose relief is part of the crust the law reads. CORRECTED (`land_copy::freeboard_with`, the law's bisection over the dry field with the relief in it; the first land 23.5 → 28.8 % land): (c) solves to 24.60 % land (its twin 24.62 %), the plains and the mountains stands 100 % land at 238 / 180 m over the sea, the rivers 18.7 % on a grid line, straight runs of 82 km+ from 0.69 % of the river nodes, the old plains' relief 190 / 294 / 352 / 408 m at 110 / 300 / 600 / 1 200 km; the Andean plateau keeps some straight east-west valleys that (a) removes. ★ THE SECOND CLIFF'S CAUSE FOUND (the copy's history of the Andean coast tile after every process; `band_history --stages`): nothing moves the cliff's nodes until the Andean window opens 124 Myr ago; the belts' law raises its wedge only on a node whose crust share is at least one half (`crust ≥ 128`), so the Andean plateau (4–8 km) stops dead at the continent's own half-share line, 200–345 km inside plate 1 — MEASURED, the solved ground falls 3 648 → 570 m between two nodes of share 135 and 124 (today's world the same). THE CURE BENCHED (`bins/src/belts_copy.rs`, THE CONTROL with both candidates off MATCHES the game's belts, 417 241 wedge nodes): the law reads the node's crust share continuously — a node of share s takes in s of the margin's rock, and the room's profiles blend the continental and oceanic profile by s; solving now with (c), the margins, the spread, at 414 and 828 passes with their twins.
- 2026-10-06 — THE CRUST-SHARE WORLD MEASURED ((c) + the margins + the spread + the share read continuously; 414 and 828 passes, each with its twin; no rock lost): BOTH COASTS OF THE ANDEAN COAST TILE DRAW ONE SMOOTH LINE (the south coast's column at i = 1120 falls 4 167 → 2 051 m over five nodes where it fell 3 648 → 570 m in one); the coast slope's 99th percentile 19.0° → 10.1° (Earth at most 14°); land 24.18 % (twin 24.10 %), mountains 2.81 % (2.42 %), rivers 19.4 % on a grid line, straight runs of 82 km+ 0.94 %. THE OLD PLAINS' RELIEF READ WITH EACH WORLD'S OWN BELT MASK (the game's mask counted some of each world's belt land as plains, so section 7's rows read high): (c) corrected 133 / 202 / 263 / 333 m and the share world 126 / 193 / 262 / 331 m at 110 / 300 / 600 / 1 200 km (Earth's stable continents 131 / 216 / 269 / 328 m). THE GATE UNDER B54's NOISE RULE: (c) corrected passes every reading but plate 13's mean (−13.7 %; its plains' twins 1.60 / 2.75 points apart); the share world's twins tighten (plains 0.40 / 0.11 points) and it passes every share, the relief and the old plains, and misses two plate means — plate 5 −10.2 % (206 → 185 m) and plate 13 −12.3 % (272 → 238 m), old low plains moving 21 and 34 m. The owner's word owed on the share cure and on the two plate means.
- 2026-10-06 — RULING B61 (the share cure into generator 26; the gate's cause first). THE GATE'S MISS ANALYSED (the share world, 414 and 828 passes with their twins, node by node; the sea the same, 3 663 / 3 664 m): the finer axis lowers HIGH ground more, by height — plate 5's land at 0–100 m +20 m, 300–600 m −68 m, 600–1 000 m −81 m, over 3 km −300 m; its old plains 345 → 296 m; plate 13 −404 m on its land at 1–3 km and −184 m on its belts, −11 m off them; plate 10 −8.5 m. The suspect: the joint law's one implicit step per sweep under-erodes relief that decays with no uplift (for `n` = 2.2 a long implicit step leaves high ground higher than the exact decay), and form (c)'s first relief gives the old plains more relief to decay. THE TEST running: 414 passes with 4 and 8 sweeps a pass (the same routings) against the 828-pass world.
- 2026-10-07 — THE SWEEP TEST (the share world at 414 passes with 2 / 4 / 8 sweeps a pass against 828 passes with 2): plate 5's mean 207 / 194 / 185 against 188 m — IT FOLLOWS THE SWEEP'S STEP (the implicit step's error; more sweeps a pass cure it); plate 13's mean 271 / 267 / 267 against 236 m and plate 5's old plains 345 / 334 / 342 against 296 m — THEY DO NOT: they follow the number of passes itself (the routings, or a process run once a pass). Running: the bench's ledger BY PLATE (each plate's volume change by process over the solve) for 414 passes × 8 sweeps against 828 passes × 4 sweeps — the same sweep step, so only the pass count differs.
- 2026-10-07 — THE GATE'S CAUSE FOUND (B61 item 2; the bench's LEDGER BY PLATE, 414 passes × 8 sweeps against 828 × 4 — the same sweep step): every process but the rivers' sweeps is the same on both axes (craters, talus, uplift, the peak law equal; the ice within 0.04 million km³); the sweeps cut 2.2 % more on plate 5 (−99.75 → −101.97 million km³) and 6.5 % more on plate 13 (−32.44 → −34.56), the rebound giving part back. THE MECHANISM: the finer axis keeps less land in CLOSED BASINS from 1.5 Gyr ago on (1 000 Myr ago 12.8 against 14.5 million km²; 50 Myr ago 7.0 against 8.4), basins open 17 % more often (the summed opened area 1.13 against 0.96 × 10¹⁴ m²), and 2.2 % more rock reaches the sea — a closed basin opens only at the next routing, once a pass, so on the coarser axis each capture waits up to a pass and the rivers start cutting into it later; the older landscape's relief gives the old plains many more hollows. With the sweep's step (plate 5's mean 207 → 185 m with 8 sweeps a pass, the 828-pass world 188 m) the two causes are NUMERICAL, a B39 matter. The owner's word owed on the cure.
- 2026-10-07 — RULING B62 BUILT IN THE GAME, UNCOMMITTED, UNDER MEASUREMENT: `SUB_SWEEPS` 2 → 8; THE CAPTURE INSIDE THE SWEEP (`MacroSolve::spill_now`: a closed body's spill is the routing's, or its saddle's height now where a river has cut it lower; `drain_to_saddles`: at each sweep's start a closed body's standing water drains to that spill; the deposit fills a body only to its spill as it stands now). A new test (`a_cut_saddle_lets_a_closed_hollow_go_in_the_same_sweep`: a lake at 105 m under a 109 m spill whose saddle a river cut to 92 m drains in the same sweep, and the hollow fills only to the saddle and passes the rest to the sea, no rock lost); the moon tests count 414 × 8 sweeps; 274 terrain tests pass; format and lint clean. Running: the gate (the share world at 414 and 828 passes, each with its twin).
- 2026-10-07 — B62's GATE MEASURED (the share world with 8 sweeps a pass and the capture inside the sweep; 414 and 828 passes, each with its twin; no rock lost; the four runs' wall clock includes a sleep of the machine — their CPU time is the measure): under B54's noise rule EVERY READING PASSES BUT ONE — land −0.42 pt, plains −1.44, tablelands +0.99, mountains +0.45, land over 1 km −1.10; the old plains' mean −5.1 % and median −2.9 %; relief p50/p90/p99 +2.7 / +0.9 / +8.8 %; plate 1 −0.4 %, PLATE 5 +4.2 % (CURED: 206 → 185 m before), plate 10 −1.9 % — and PLATE 13's MEAN −11.9 % (261.5 → 230.5 m; its twins 2.7 / 2.2 % apart; the tolerance 10 %), against −12.3 % before the cure: the capture inside the sweep does not move it. Plate 13 loses its height off the old plains (its old plains 143.5 → 137 m; the rest of its land, belts and plateaus, about 740 → 595 m) and 0.9 million km² of its land on the finer axis. Plate 5's old plains still read 346 → 296.5 m (not a gate reading). THE COST, MEASURED (one timed run beside the others): the solve of 414 passes × 8 sweeps 3 225 s (generator 25's pin solve 1 998 s); its sweeps' time grows near the present (0.55 → about 9 s a pass) because the landscape's time makes more land active, not because of the cure; the first land with its 64 sub-cells a node 168 s (24 s before). The owner's word owed on plate 13.
- 2026-10-07 — GENERATOR 26 BUILT IN THE GAME, NOT COMMITTED, THE PINS NOT YET MOVED (B59 item 4, B60 item 1, B61 item 1; the gate above holds the world): `vd_terrain::land` — each node its cell's mean over 8 × 8 sub-cells (`CELL_SUBCELLS`), the margins by kind (`margin_width_m`: the Andean coast by the interface's 23° dip, the rifted margin by the necking instability, the transform's named 50 km), the sourced spread (`EARTH_CONTINENT_SPREAD`), the older landscape's relief (`older_landscape_m`, β 2.09, 131 m at 110 km, its own stream `salt::OLDER_LANDSCAPE`) read by the freeboard law, the room's profiles blended by each sub-cell's crust share and the Andean trench's inner wall; `vd_terrain::belts` — a node takes in its crust share of the margin's rock, the Andean wedge rises from the coast; `GENERATOR_VERSION` and `ARTIFACT_KEY_GENERATION` 26 (the declared tag 6 435 761 202 656 745 901). The bench copies follow the game (their default is generator 26; each law can be taken out, `phase2-margins` and the like; `LandLaws::GENERATOR_25`). MEASURED: THE GAME'S FIRST LAND EQUALS THE BENCHED WORLD'S BYTE FOR BYTE (every height and the belts' mask, the frozen coast bench of the share world against the new one; the belts' law raises the same 483 928 nodes); both controls MATCH. ★ A FINDING: the Andean trench's inner wall sinks the continent's outer margin, and the province rule names continental crust that sinks "rift basalt" — on the home planet 12 609 nodes along the Andean margins (generator 25: none; its 95 906 convergent rift-basalt nodes are all island arcs, which is lawful), so a forearc strip takes basalt's hardness; the rock-map test's own statement ("a rift with no rifting") goes red. The owner's word owed on the forearc's rock. Tests: the margins' widths by kind, the dip's tangent by the fenced series, the older landscape's 131 m at its lag on the moon, no continental node on an exact flat.
- 2026-10-07 — RULING B63 (the owner chose every recommendation): plate 13's cause first (the ledger by plate, 414 × 8 against 828 × 4 sweeps, running); a sinking forearc is deep sediment; the window now as a preview. BUILT: THE PROVINCE RULE READS THE BOUNDARY (`land::province_of` takes the node's boundary kind and whether the plate across it is continental): continental crust that sinks where the plates push together is DEEP SEDIMENT (a forearc under the trench's inner wall; rift basalt only where they pull apart), and — the same principle, MEASURED on the coast bench's split — oceanic crust that rises where it dives under a continent is DEEP SEDIMENT too (the crust share's blend lifts the diving plate's partly continental cells; 25 073 home-planet nodes were named rift basalt, generator 25 none; the island arcs where two oceans meet, 72 291 nodes, stay rift basalt). THE FULL-SOLVE CHECK: the game's own generator-26 solve (before the two rock fixes; `golden_z_record`, 3 315 s beside other jobs) has the gate run's digest [0xfb8a_4a05_7ec1_6194, 0xf172_bf5a_d4dc_2cef] — the game solves the world the gate measured, byte for byte; its pins (the sea 3 663 m, the ocean 76.39 %, the identity 0xb177_80c6_b936_62cd) are NOT the final ones (the rock fixes and plate 13's cure come first; the generator-25 golden file is kept aside). Tests: the land tests and the lake test pass on generator 26 (the moon's two-plate tests restated: a trench at the Andean boundary on both sides, no folded belt without a ridge to time the wedge, no shelf and no pocket on the first land, the diving plate's 436 lifted nodes sediment; the dug-hollow test states what the dig guarantees — a partly full bowl — since the dig opened older hollows, 98 → 97). THE WINDOW PREVIEW: the generator-25 cluster stopped, the release binaries built with generator 26 and the forearc fix, the cluster up (slot 37), a headless capture client at the old stand to boot the home planet; its first solve started 12:02:51.
- 2026-10-07 — THE WINDOW PREVIEW OF GENERATOR 26 (B63 item 3): the owner looked and recorded a video (slot 37; the preview world is generator 26 with the forearc's rock, before the diving plate's — digest [0xb179_9d8c_793a_8c63, 0x9a01_5040_bf52_ad68], the sea 3 662 m; the home planet's first solve 3 514 s in the shard; the stand from the shard's own store by `bins/examples/window_stand.rs`, the gate's 15° rule, 16.3° S, 40 m over the sea; test hulls 9 and 10 berthed beside it — hull 9 flew out to the galaxy, which holds it now). FOUND ON THE WAY: a client built after a golden-fields change states another world identity than the running gateway, and the gateway refuses it (`world_refused`) — cured by building both from one golden text (a restored file needs a new modification time, or cargo keeps the old text). THE OWNER ASKED whether every planet solves for about an hour when a player first reaches a new system: yes, today, once per planet in the world's life (then the store serves it), the planets of a system in parallel, the first visitor seeing the seed's own ground replaced when the artifact lands — a seam; the cures (a parallel solve, a solve ahead of the player by the reach rule) are owed a measurement and a design (the ground step design's Q8).
- 2026-10-07 — PLATE 13's CAUSE, FIRST READING (B63 item 1; the ledger by plate on generator 26 with both rock fixes, 414 passes × 8 sweeps against 828 × 4 — the same sweep step): plate 13's mean 263 → 232 m (−11.8 %) and plate 5's 120 → 67 m; every process but the rivers' sweeps equal on both axes; THE RIVERS CUT 7.1 % MORE ON PLATE 13 AND 10.3 % MORE ON PLATE 5 on the axis with twice the routings, the rebound giving part back. The pass ledgers: the closed land at each time now nearly equal (1 000 Myr ago 11.68 against 11.59 million km² — the capture inside the sweep works there), but the finer axis OPENS 28 % MORE BASIN AREA over the age (1.13 against 1.45 × 10¹⁴ m²) and closes 26 % more, and 4.8 % more rock reaches the sea: each routing finds the basins and the water's ways afresh, so twice the routings re-route the water sooner. RUNNING: 414 passes × 8 sweeps with the water routed 2 and 4 times a pass, and 828 × 4 routed twice (a bench switch `@R`, `Laws::routings`, in the copy only) — whether plate 13 follows the routings alone.
- 2026-10-07 — PLATE 13's CAUSE FOUND (B63 item 1; the bench's routings counted apart from the passes, `@R`): plate 13 follows THE ROUTING COUNT ALONE — its mean 263 / 218–232 / 214–215 m and its cut 32.41 / 34.71–35.09 / 36.10–36.19 million km³ at 414 / 828 / 1 656 routings over the age, 414 and 828 passes agreeing within a metre at 1 656 — and converges (+7.7 %, then +3.5 % a doubling); plate 5's old plains converge more slowly (345 → about 317 → about 299 m); a plate's whole-land mean swings with its dry basins under the sea level (plate 5: 61 to 365 m under one law). RULING B65: FOUR ROUTINGS A PASS (built, `solve::ROUTINGS`, `Schedule::routings`, `Schedule::routes_before`: the water routed again before sweeps 2, 4 and 6; the plain driver `solve` too; the bench copy follows the game's schedule, `@R` sets it) and THE GATE READS EACH TRACKED PLATE'S OLD PLAINS' MEAN (`gate_b65.py` beside the runs). RUNNING: the gate's runs routed four times (414 passes and its twin; 828 passes and its twin).
- 2026-10-07 — RULING B64 BUILT (not committed; the owner: "Can we give more cores for passes to build the realm for the first time?"): THE FIRST SOLVE ON MORE CORES, THE SAME BYTES — `vd_terrain::par` (`Cores`, an operational word state equality ignores; `ranges`, `per_range`, `map` on the standard library's scoped threads, each thread writing only its own slot), and on the cores: the first land's two sub-cell loops (`land::initial_land_on`), every climate (`climate::climate_on`), the routing's receivers and the flats' receivers, the descent's way down (`lakes::descent_over`, the ends in order on one thread), THE SWEEP BY RIVER BASIN (`MacroSolve::basin_groups`, `sweep_group`: whole drainage trees to each core, the largest first, each core's nodes copied into its own cells and swept in the solve's own order, a node outside the order read as a root it never moves; the deposit after it on one thread) and the rebound (block sums by bands of whole block rows, integer weight sums, each node's lift by ranges); `solve::solve_full_on`, `artifact_worker::run_solve_on`, `ThreadedWorker::with_cores`; the shard reads `VD_SOLVE_CORES` or takes half the host's cores. THE PROFILE behind the choices (a symbolized solve, pass 50): the priority queue's pops (the routing's flood and the lakes' hierarchy, still on one core), the 128-bit divisions of the Rho8 bearing and the deposit's fill, the descent, the budget, the rebound's smooth read, the lattice's neighbours. Tests: the cores' words, the ranges, a short wet solve of the moon on one core and on three — the same state, facies and report — and a ring of receivers as a read-only root. OWED: the timing after the gate's runs (one job at a time), the digest unchanged by the pin gate, the hard steps (the flood and the lakes' hierarchy) measured before any work on them.
- 2026-10-07 — CHECKS ON GENERATOR 26 WITH B64 AND B65: the terrain crate's 281 tests pass (the cores' identity on the wet moon, a ring of receivers, the routings' rule); format and lint clean on the terrain and bench crates. FOUND by the coverage gate: the client's `the_lane_builds_on_the_artifacts_field_and_waits_for_its_tiles` asks for the recipe's own slice before the field says where the ground stands, and on generator 26's moon that slice stands farther from the solved ground than the hole rule's reach (four slices), so alone it named a hole — the test now releases it first and uses the air slice over the field's span as the column's empty chunk (the rule unchanged). A defect in my own first sweep code was caught by the suite and cured (a tree size taken one too low for a node that roots no tree; release builds would only have mis-dealt the load). RUNNING: the coverage gate again; the gate's runs routed four times.
- 2026-10-08 — B65's GATE MEASURED, RULING B66 (the rulings file): plate 13 cured by four routings (−3.2 %); PLATE 5's OLD PLAINS FAIL, 300.5 → 257.5 m (−14.3 %; its twins 1.7 / 4.3 % apart), and do not converge over the routings (345 / 305–329 / 294–303 / 252–263 m at 414 / 828 / 1 656 / 3 312); B66: plate 5's cause first, the pins wait. THE PARALLEL SOLVE ON THE HOME PLANET (B64): the bench copy's 414-pass solve on three cores reads every number and the digest [0x588d_27d7_c4d3_eb01, 0xbf77_3fdd_99ac_bbce] of the same solve on one core, line for line. THE COVERAGE GATE (HR5) RED, and its causes: (1) MY OWN DEFECT — a text cut of 2026-10-07 (the rock-map test's shelf part, cut to the next test by a text index) also deleted the four generator-26 land tests written that morning (the dip's tangent, the margins' widths by kind, the older landscape's 131 m at its lag, the margin's closed step); RESTORED from the session's record with their two later edits, all pass; (2) the client's hole test now holds two air slices over the field's span (one column, named once); (3) the rock-map test's belt check met no node and now counts them (the room raises no continental node on this moon). Under ruling B29's rule (a change leaves the files it touches at 100 %), the older misses in the touched files closed in this change: joined test checks split and test messages' values bound; direct tests of the lake's fill level, the kept crater share (now its own function) and the freeboard law on a field of ocean floor; the full solve reads its lakes through one rule, the first reading too; the dug bowl's trials dug on copies of the field; same-bytes rewrites of guards no body reaches (the climate's datum and wet share over an empty field, the step sum's unhalvable level) and bitwise tests in the lakes' hierarchy; the chunk test's bed check reads the pair its hardness names; THE ERODIBILITY'S CEILING at shale's share REMOVED (it never bound — no province holds a rock softer than shale; ruling B23; the caps list's row 54, which it lacked). The terrain crate's 287 tests pass, lint and format clean; the coverage gate runs again after the runs. RUNNING (B66): 414 passes routed eight times and 828 × 4, each with the ledger by plate; 414 × 4 and 828 × 4 with the bench's new LEDGER BY PLATE AND PASS (`<case>.plates.csv`) and the field dumps with each node's cause and where its water ends.
- 2026-10-08 — B66 FIRST READINGS: 414 passes routed EIGHT times read plate 5's old plains 292 m (four times 303 m, the 828-pass axis 252–263 m): THE ROUTING COUNT ALONE CARRIES ABOUT 11 m OF THE 40 m. The ledger by plate on the three axes: craters, talus, ice, uplift and the peak law EQUAL; only the rivers' net cut and the rebound differ — on the finer axes plate 5 loses LESS rock in all (net −14.1 / −11.6 / −13.2 million km³) while its old plains sink and its land's mean rises (61 / 137 / 92 m): rock moves from the plains into the plate's own dry basins under the sea level, and the old plains' class grows (20.9 → 22.4 million km² at 828 passes: low ground beside the filling basins joins it). The 828-pass solve on three cores reads every number of its one-core run (B64). RUNNING: the two splitting runs (414 passes with 16 sweeps and 8 routings — only the sweep's step finer; 828 passes with 4 sweeps and 4 routings — only the once-a-pass work twice as often) and the 828-pass run with the ledger by plate and pass and the field dumps; the coverage gate starts when they end. RULING B67: the weather step designed now as documents by agents (four readers running), built in its B35 place.
- 2026-10-08 — PLATE 5's CAUSE FOUND (B66; the ledger by plate and pass, the field dumps with each node's cause and drainage, the two splitting runs). WHERE: on the same ground — the 19.5 million km² that are old plains on both axes fall 315.7 → 276.3 m (−39.5 m; node by node −236 / −23 / +113 m at 10 / 50 / 90 %), most in the high plains beside the plate's dry basins (ground draining into a closed basin −58 m, to the sea −22 m; plains at 400–800 m −100 m, over 800 m −216 m). WHEN, TWO NUMERICAL PARTS: (1) THE LONG HISTORY — at 50 Myr ago the calm plains read 323 m (414 passes × 4 routings), 287 m (828 passes × 4 sweeps × 4 routings: only the once-a-pass work finer), 276 m (414 passes × 16 sweeps × 8 routings: only the river's step and the routing finer) and 274 m (828 passes × 8 × 4): the finer river step reaches the finer axis within 3 m; (2) THE END — the sea and the climate re-solve every 20 passes (`CLIMATE_EVERY`), so near the present the sea stood still from 242 to 17 Myr ago (414 axis) while the young belts rose (95 % of plate 5's uplift in the last 27 Myr); one re-solve raised it 53–60 m (the land 30.2 → 24.2 % of the globe; every plate floods), 4.8 million km² of plate 5 left the connected ocean (a dry basin under the sea's level), and that re-solve fell 17 Myr ago on one axis and 8.6 Myr ago on the other — the plains' last recovery (+13 to +42 m) followed the axis. The final readings: 303 (414 × 4), 292 (414 × 8 routings), 294 (414 × 16 × 8), 295 (828 × 4 × 4), 263 / 252 m (828 × 8 × 4 and its twin). RULING B68: bench both cures — the river's step ×2 (16 sweeps, 8 routings a pass) and the sea and the climate re-solved every pass (the bench's `^C`) — then the gate with twins; six runs started 16:31 (414 and 828 passes with both cures, each with its twin; the sea's cure alone on both axes); the coverage gate after them. The weather step's design (B67) written, reviewed (three adversarial reviews, 111 findings) and verified: `docs/investigation/2026-10-08/weather_step_design.md`.
- 2026-10-08 — B68 FIRST CURE READINGS. THE SEA AND THE CLIMATE RE-SOLVED EVERY PASS (the bench's `^1`), today's river step: 414 against 828 passes (single runs) — plate 5's old plains 269 → 257 m (−4.5 %; before the cure 303 → 263 m, −14.3 %), plate 1 147 → 154 m, plate 10 302 → 299 m, plate 13 136 → 133 m, the old plains' mean / median 262 / 162 → 263 / 165 m, the shares within 0.5 points, the relief within 4 % — every reading inside B47's tolerance. The cure moves the WORLD at one resolution too (414 passes: the old plains 280 / 174 → 262 / 162 m; plains 38.4 → 42.8 %; plate 1's old plains 182 → 147 m): the climate's and the sea's spacing (every 20 passes) was a large numerical factor everywhere. Its price: the climate's share of a run about a fifth (1 762 of 9 274 s at 414 passes, beside five other runs). BOTH CURES at 414 passes (16 sweeps, 8 routings, the sea every pass): plate 5 259 m (twin 265 m), plate 13 128 / 132 m, plate 10 296 / 297 m, plate 1 145 / 151 m, the old plains 260 / 162 (264 / 167) m. RUNNING: both cures at 828 passes with its twin (the full gate); the sea cure's twins on both axes (a full gate for the cheaper cure); the coverage gate after them.
- 2026-10-09 — B68's TWO GATES MEASURED (414 against 828 passes, each with its twin; the noise rule of B54/B56; `gate_b68.py`). THE CHEAP CURE — the sea and the climate re-solved every pass, today's river step (8 sweeps, 4 routings): THE GATE PASSES on every reading — plate 5's old plains −9.1 % (269 / 304 → 257 / 264 m; inside even the plain 10 %), plates 1 / 10 / 13 +5.9 / −0.2 / 0.0 %, the old plains' mean / median −0.7 / −1.7 %, the plains share +0.78 pt, the relief at 99 % −11.3 % (inside its noise, 15.4 %). BOTH CURES — plus 16 sweeps and 8 routings a pass: THE GATE FAILS on the plains share (+2.28 pt) and the tablelands (−2.86 pt); plate 5 +6.1 %. THE NOISE GREW with the sea every pass: one twin of a pair can end in a visibly other state (the cheap cure at 414 passes: plate 5 269 / 304 m, plains 42.8 / 40.7 %; both cures at 828: the old plains' mean 263 / 297 m, plate 13 128 / 159 m) — the late event (the young belts cut a large sea off plate 5 in the last 5–10 Myr; each pair tracks within ~4 m until 10 Myr ago); both cures' failure is about that noise's size, so one twin an axis cannot settle it. THE TIMES (not clean: four to eight runs shared the machine): 414 passes today 5 641 s, the cheap cure 8 024–9 432 s (the climate a fifth of it), both cures 15 346 s; a clean reading owed. The owner's word owed on the cure.
- 2026-10-09 — RULINGS B69–B71: the cheap cure (the climate and the running sea every pass) goes into generator 26, the noise rule as ruled, and GENERATOR 26 CLOSES BY A FIXED LIST (the cure, a clean timing, the pins and the pin gate, the coverage gate, the census and pictures on three bodies for the owner's look); THEN, on the owner's word, THE MOVE TO BEVY 0.20 comes before R2's bake (B70); the frozen pictures follow quality (B71: re-frozen when better by the gates and side by side, a worse one a defect). THE MIGRATION'S DESIGN written, reviewed and verified: `docs/investigation/2026-10-09/bevy_020_migration_design.md` (revision 3; three readers, three adversarial reviews with 79 findings, a verifier; a spike S0 first; four roads, two steps recommended, about 31–45 working days, ESTIMATE; a fixed closing list in which every red ends within one working day in a cure, the owner's ruling or a registered item; 17 owner questions). The coverage gate of the current tree running (the terrain tests under instrumentation), the cure after it.
- 2026-10-09 — THE COVERAGE GATE (HR5, `just coverage-fast`, started 01:51, ended 14:41): EVERY TEST PASSES on every Tier-A crate; the real misses fell from 69 to 2, both branches in test code (a min/max loop in `artifact::tests::a_pyramid_level_reads_as_a_coarse_field`, a joined check in `land::tests::the_margin_closes_the_plates_step_and_no_continent_is_flat`), fixed after the run with the same checks and no branch (both tests pass, lint and format clean); the gate's re-run (about 9 hours) is owed after the owner's machine restart. COMMITTED on the owner's request before that restart, with generator 26 not yet pinned (the release pin gate red until the cure and the pins; the picture references from generator 22).
- 2026-10-09 — GENERATOR 26's CLOSE STARTED (ruling B69's list; the owner's order of the day: the cure, then the pins from the game's own solve with a profile, the faster solve beside them, ONE coverage run over both, the clean timing only on the owner's word, then the census and the pictures). THE CURE BUILT: the climate and the running sea are re-solved at EVERY pass — the schedule states no climate spacing any more (`CLIMATE_EVERY` and `Schedule::climate_every` removed, so no branch of the game's solve waits for a spacing and the coverage gate has none to miss); the bench copy keeps the spacing as its own resolution (`Laws::climate_every`, the bench's `^C`, default every pass); the census tool's `VD_CENSUS_CLIMATE_EVERY` removed with it; `GENERATOR_VERSION` stays 26 (its notes' item 7). The terrain crate's 287 unit tests and its 9 other tests pass in release, lint and format clean. The registry holds the closing list (`DEFERRED.md`, "GENERATOR 26 CLOSES BY A FIXED LIST"). RUNNING: the bench copy's control tests; the recorder built with symbols for the profile.
- 2026-10-09 — GENERATOR 26's CLOSE STARTS (ruling B69's fixed list; the owner accepted the order: one coverage run over both code changes, the clean timing on the owner's word). ITEM 1, THE CURE, BUILT: the game's solve re-solves the running sea and the climate at EVERY pass and its schedule states no climate spacing any more (a spacing of one would have left a branch no solve takes, red under HR5); the bench copy keeps the spacing as its own resolution (`^C`, default every pass). CHECKED: the terrain crate's 287 tests and its 9 integration tests pass in release; the bench copy's control is still the game's own solve (the moon, 310 s); lint and format clean on the terrain and bench crates (one older format miss in the bench formatted). RUNNING: the pins from the game's own solve on one core (the reference the all-core pin gate must equal, B72), sampled every 15 minutes for the faster solve's profile. The release pin gate stays RED until the pins land; the registry carries the list (`DEFERRED.md`, GENERATOR 26 CLOSES BY A FIXED LIST).
- 2026-10-09 — GENERATOR 26's PINS RECORDED (B69 item 3 (3); the game's own solve on ONE core, `just golden-z-record`, not committed): the identity word 0xac9e_c6e9_825d_d71a, the sea 3 660 m (generator 25: 3 487 m), the ocean 76.04 % (75.88 %), the artifact's digest [0x6f92_ab73_2b8f_e622, 0xab3a_2d52_064b_b265], the golden field; the terrain crate's 292 tests and 9 integration tests pass on them. The solve took 11 383 s with the machine paging (its swap 9–13 GB; not a timing). ITS PROFILE (every 15 minutes): on one core the CLIMATE is the largest step — most of it the lattice bending each node's direction about eleven times a call — then the lakes' budget, the routing's flood and the running sea. THE FASTER SOLVE (B72 item 1), built beside it, the same bytes by tests against one core at every step: the routing's flood and the sea's reach as one tiled priority flood (Barnes 2017, `flood::fill`), the sea's sums, the ocean's mask (tiles joined), the budget's order (a parallel key sort) and its flats' search, the sweep's neighbour lists (and its hollows kept by place), the deposit's walk down the river trees, the climate's directions once a call (213 MB for the call), the water tree's steps, and the whole-field loops of the routing, the sweep's write-back, the climate's rows and the lakes' levels. FOUND: in a WET body the routing's flood, flat walk, order and discharge run four times a pass and the budget's own tree replaces them before anything reads them — only its ocean label and its report are used (the owner's decision owed). RUNNING: the pin gate on all 14 cores with the faster solve, against the one-core pins.
- 2026-10-09 — THE RELEASE PIN GATE ON THE FASTER SOLVE IS GREEN (B69 item 3 (3); B72 item 1): on all 14 cores the faster solve gives the one-core pins byte for byte — the digest [0x6f92_ab73_2b8f_e622, 0xab3a_2d52_064b_b265], the sea 3 660 m, the ocean 76.04 %, the golden rows — in 2 179 s (one core: 11 383 s while the machine paged; not a clean timing). The gate's own copy of the artifact's key generation corrected 25 → 26 (generator 26's). The workspace compiles; lint and format clean; the bench copy's control still equals the game's solve. STILL ON ONE CORE (14-core profile): the budget's merge sweep about 15 % of the wall time, the receiver order 6 %, the routing's flat walk 5 %, the river-tree deal 4 %, the water tree's spill walk 3 % — half the wall time is serial. NEXT on the list: the coverage gate (once, alone), the clean timing on the owner's word, the census and pictures; the owner's decision on the routing's unread work in a wet body owed.
- 2026-10-09 — RULING B73 (the rulings file): the routing's unread work in a wet body SKIPPED FOR NOW, the faster solve STOPS HERE (the steps still on one core registered), Docker stopped. BUILT: a wet pass's routing is the ocean's label alone (`MacroSolve::label_for_budget`; the bench copy mirrors it); the test `a_wet_pass_reads_only_the_routings_ocean_label` proves the two ways leave one state; the terrain suite and the bench copy's control pass; THE RELEASE PIN GATE GREEN again on 14 cores (the same digest, sea and share) in 1 734 s against 2 179 s (not a clean timing). NEXT: the coverage gate, alone.
- 2026-10-10 — THE COVERAGE GATE (HR5) over the cure and the faster solve: 15.9 h at opt-level 0, EVERY TEST PASSED, FAILED on 4 real misses in one place (the deposit's lone-outlet pass, a path no solve reaches; a test written for it). RULING B74 (the owner: "we are waiting for tens of hours instead of building the game"): tests only after a substantial change and on the owner's word; the faster coverage build (opt-level 1, its proof RUNNING on a byte-identical copy of the source) and the shared test solves (one moon solve per kind per test binary, on all cores) BUILT; the visual gates more often.
- 2026-10-10 — THE FASTER COVERAGE BUILD'S PROOF STOPPED (the owner: "Stop everything"): at opt-level 1 ordinary tests ran ~6 times faster but the whole moon solves gained nothing; MEASURED, ~85 % of a solve under the coverage build is the fenced number helpers (Gf exp, from_i64, mul, div, ln), mostly the joint law's root; the recipe is back at level 0; a level-3 trial is the open next step on the owner's word. Nothing runs.
- 2026-10-10 — GENERATOR 26 CLOSES BY WAY A (the owner: "A: close gen 26 today"): THE COVERAGE ITEM CLOSED — the full run of 2026-10-09/10 stands for every file but its 4 misses, and coverage of the new test alone reaches them; the terrain suite (294 + 9, 58 s in release, was ~160–180 s) and the client crate (393, 24 s) pass with the shared solves. NEXT: the clean timing (2 runs on 14 cores: HEAD with the cure through its bench copy, today's code through the same bench), then the census and the pictures on three bodies for the owner's look.
- 2026-10-10 — RULING B75 (the rulings file), after the owner's window look on generator 26's solved ground (the stand at 16.3° S, 166.5° W, 84 m over the sea's level, the star 15° up, hull 12 berthed 40 m ahead; the home planet's first solve in its shard 2 245 s on 14 cores beside three other bodies, the digest the pin's): "it looked good, but it still VERY far from believable terrain"; the worst — THE SHAPES, THE SURFACE, NO WATER AND NO COVER. LOOK FIRST: GENERATOR 26 CLOSES ON THE LOOK (the census and the pictures registered, not done); BEVY 0.20 WAITS; R2's SMALL FIRST SLICE NOW (one region eroded at 1 km on the bench + a shaded picture); A FIRST SURFACE LOOK BY LAW BESIDE IT (rock on the steep ground, soil in hollows, snow by the climate law); checks by look; the heavy gates only on the owner's word. Seen in the client's log during the owner's climb: "the terrain releases a realm's band wholesale in one frame" (up to 1 131 chunks in one frame) — a possible pop, not yet judged.
- 2026-10-10 — THE FIRST SURFACE LOOK BUILT (ruling B75 item 4; not committed; the registry's entry THE FIRST SURFACE LOOK): bare rock by the soil law's critical slope (K2, `S_c` 1.25) on each vertex and its morph target, snow over the summer's freezing line (Egholm et al. 2009) painted from the realm's band table, soil the rest; lint clean on four crates, no test run (B74). MEASURED in the client's log: the home planet's summer line stands 2.3 km over the sea at the equator, 13.2 km at 45° and 17.7 km at the poles (the 55° tilt: the coldest year at the equator, hot polar summers), so perennial snow lies only on equatorial highlands. HEADLESS PICTURES (no window): at the window stand (16.3° S) soil only, the hills too gentle for rock; 1.5 km over the highest equatorial summit (5° S, 5.8 km over the sea, `examples/surface_stand.rs`) the summit and the far plateaus are white over the line, the lower ground soil — and the snow ends at a SHARP CONTOUR, and NO ROCK shows (no slope near 35°): the rock waits for the shape (R2, R3), the snow's edge for the aspect law (A4) and the dropped variance. R2's slice 0 on generator 26 (the belt's tile, face 5, Rho8): 10 Myr moved the ground 23.5 m on average, G-DOSE 88 % (far from steady), Hack's n 0.18 → 0.32 (0.39 at 20 Myr); the pictures barely change and show thin lines along the grid; longer doses (50 Myr, 500 Myr, 5 Gyr) running.
- 2026-10-10 — R2's GRID LINES MEASURED (ruling B75 item 3; the owner: "cure the lines first"; the bench only, nothing committed). The bench gained THE HILLSLOPE LAW (`--r2-creep`: Roering, Kirchner & Dietrich 1999, `K` 0.003 m²/yr, `S_c` 1.25 — the surface's own; the isotropic nine-point stencil; past `S_c` a link creeps nothing and the talus carries it; at most one link a step passed 0.9 `S_c`) and THE STRIPES reading (the second difference's energy over the first's per axis; smooth ≈ 0, a two-cell wave 4). MEASURED at 500 Myr on the belt's tile, every run steady (G-DOSE 0.4–0.8 %) and inside Hack (n 0.517–0.553): the start 0.06/0.05/0.11; D8 1.76/1.95/2.00, D∞ 1.77/1.95/2.03, Rho8 1.73/1.90/1.99; with the hillslope law 1.51/1.71/1.74, 1.52/1.70/1.78, 1.48/1.64/1.73; the valleys' lean 23.7–25.1 % against 22 % neutral. So THE STRIPES ARE THE GRID'S OWN SCALE, NOT THE ROUTING: at 1 km every cell erodes into its own channel (real valleys are narrower than 1 km under Earth's hillslope numbers), and the hillslope law cuts the wave by about 13 %. 50 Myr is not steady (G-DOSE 28 %); 500 Myr and 5 Gyr are (0.8 %, 0.1 %). NEXT (the owner's word): the cell at which the valleys resolve (a finer-cell bench), the sub-grid closure in the literature, and what R2 then draws.
- 2026-10-10 — RULING B76 ("we rely on the visuals first, even when we are building the game"; the owner on the 256 m pictures: "still a lot of strait lines"). THE SCALE MEASURED (the bench's `--r2-cell-m`/`--r2-nodes`, Rho8, 500 Myr): the stripes 1.48–1.73 at 1 km, 0.82/1.00/1.05 at 512 m, 0.15/0.33/0.27 at 256 m and 0.02/0.12/0.07 at 128 m WITH the hillslope law, but 1.89/1.86/2.06 at 256 m WITHOUT it — the law removes the two-cell wave once the cell is fine enough for it to act (256 m and finer are not yet steady at 500 Myr: G-DOSE 12.6–23 %). THE LITERATURE (`docs/investigation/2026-10-10/r2_grid_scale_literature.md`): the game's own laws space the first-order valleys about 130 m – 1.9 km apart (`l_c` 21–147 m by the uplift; Perron et al. 2009, Theodoratos et al. 2018), so a 1 km cell holds 1–17 valleys and cuts one-cell channels; the stripe ratio is not the defect (Earth averaged to 1 km reads about 1.9) — the DIRECTION and the ONE-CELL FORM are; graphics erodes on a random planar graph (Cordonnier et al. 2016) or in ×2 steps (Schott et al. 2024); the lawful 1 km treatment is a sub-grid closure (mean + resolved channels only); R3 about 32 m near the viewer. THE START (cause 1, `--r2-start-drawn`: the game's own drawn ground at the cell's rung, 0.4 s): THE STRAIGHT VALLEYS (the share of valley cells whose next 16 cells stay within one cell of a straight line) 25.3 % from the smooth start → 17.9 % from the drawn one at 256 m (40.8 → 21.7 % before the erosion); the tile's pictures branch and bend. NEXT: the routing that splits the water (Freeman 1991 MFD, `--r2-mfd`) on the drawn start, then the owner's look.
- 2026-10-11 — THE EARTH REFERENCE (ruling B76; the owner: "An Earth reference"): two public 1-arc-second tiles (the AWS open terrain tiles, SRTM-derived; OUTSIDE the repository in `~/voxeldust_earth/srtm1`, ruling B36) — Taiwan's Central Range around Yushan (N23 E120; the wedge's calibration body, B49) and the Oregon Coast Range (N43 W124; the hillslope law's) — read by the bench's `--earth` mode (each square cell the mean of the heights in it). MEASURED (straight valleys / stripes x·y·diagonal / lean): Taiwan 2.8 % · 1.27/1.39/1.63 · 23.0 % at 1 km, 6.1 % · 1.04/1.16/1.40 at 512 m, 2.8 % · 0.78/0.89/1.09 · 22.1 % at 256 m, 3.2 % · 0.54/0.63/0.80 at 128 m; Oregon 3.2 % · 1.85/1.81/2.12 at 1 km, 1.1 % at 512 m, 2.0 % · 1.47/1.44/1.79 · 22.8 % at 256 m, 4.4 % · 1.11/1.09/1.45 at 128 m. SO: REAL GROUND IS ROUGH AT THE CELL (the stripe ratio at 1 km is Earth's own, as the literature said — not the defect); the defects are THE STRAIGHT VALLEYS (Earth 1–6 %, the bench's best 17.9 % at 256 m) and the grid's lean (Earth 22–23 %, the bench 24–25 %); and the bench's 256 m runs with the hillslope law are TOO SMOOTH (0.14–0.33 against Earth's 0.8–1.8). Earth's pictures: the scratchpad's `earth/`. NEXT: the ×2 steps (the owner's choice), each step read against these numbers and pictures.
- 2026-10-11 — THE ×2 STEPS BENCHED (the owner's choice; the bench's `--r2-cascade 128`: 1 km at 500 Myr, then 512/256/128 m at 100 Myr each, a centred region of half the side, the start the coarser level enlarged twice plus the game's own relief between the two rungs; Rho8 and MFD, the hillslope law). THE BLOCK HOLD (each 2 × 2 block at its coarse cell's mean) FREEZES the fine levels (G-DOSE 0.0 %): straight valleys 12.3 → 17.6 → 21.3 → 31.9 % (Rho8) and 9.9 → 15.1 → 24.5 → 34.9 % (MFD) — refuted. THE NODE HOLD (the 8 km means at every level): straight 12.3/15.2/17.3/27.4 % (Rho8) and 9.9/12.7/13.6/31.3 % (MFD) at 1 km/512/256/128 m; the roughness (diagonal) 1.72/0.97/0.25/0.06 and 1.46/0.60/0.14/0.04; the fine levels not steady (G-DOSE 6–18 %). AGAINST EARTH (Taiwan 2.8/6.1/2.8/3.2 % · 1.63/1.40/1.09/0.80; Oregon 3.2/1.1/2.0/4.4 % · 2.12/2.01/1.79/1.45): EARTH STAYS ROUGH AND BENT AT EVERY SCALE; THE BENCH GROWS SMOOTHER AND STRAIGHTER AT EACH FINER LEVEL — the hillslope law wins over the stream law below about 500 m, no small valleys form, and the water runs straight down smooth planes. Cause UNMEASURED: the fine levels' dose (not steady), or the stream law's weakness at small scales on this tile (its rain and its rise; with n = 2.2 a low rise widens the law's own valley spacing, Theodoratos et al. 2018).
- 2026-10-11 — THE BALANCE MEASURED, AND THE OWNER'S VERDICT: "Today's reading is enough, and it's not good enough. The terrain should be very believable", with FOUR NEW REFERENCE PICTURES (Crimson Desert; kept outside the repository in `~/Downloads/voxeldust_references_2026-10-11/`: a forested valley with a lake under a jagged massif with rock towers and a layered cliff; a canyon with a stream between rock walls; a dry grass plain with red layered mesas under a snowy range; an aerial view of snowy peaks, forested valleys, a red rock massif and lakes in fog). MEASURED on generator 26's stored world (the bench's `--macro-rates`, the macro's own joint law at every draining dry node): THE LAND IS ALMOST STILL — the present erosion rate median 0.00005 mm/yr, 90th 0.006, over 0.1 mm/yr only 1.2 % of the land (the fast end, up to 70 m/yr at steep river mouths, is not physical: the reading fails where the final profile is steep); AND DRY — the land's rain median 383 mm/yr, at least 1 000 mm on 1.5 % of the land, 2 000 mm on 0.4 % (Earth's share over 1 000 mm is roughly a quarter to a third: an ESTIMATE, not measured here). On the belt's tile the R2 bench's hold gives a rise of 0.0028 mm/yr in 96 mm of rain, and the joint law's own valley length l_c is 369–979 m (valleys 2–12 km apart): the smooth fine levels are the laws' answer for a dry, still place, never Taiwan's. So the references cannot come from today's world by R2 alone: the gap is the world's present activity and its water, then the forms (rock control: cliffs, mesas, towers; dense branching valleys; river corridors) and the cover.
- 2026-10-11 — THE MACRO WORLD STUDIED (ruling B77 item 3; read-only; `docs/investigation/2026-10-11/macro_rain_rise_study.md`). THE DRYNESS IS NOT THE LAW'S HONEST ANSWER: (1) A CALIBRATION DEFECT — the rain belt's factor (`0.09 + 0.91·(1−u²)²`) is a share never renormalised (area mean 0.575), so the law takes Earth's 990 mm as its calibration and only removes from it (Earth's charter would read ~710 mm, INFERENCE); (2) A MISSING LAW — at a 55° tilt the annual Hadley cell vanishes (Ferreira et al. 2014) and the real circulation is a seasonal cell (B36 Q3 allowed it, never built), while the code's one fixed cell dries all land poleward of ~40°; (3) THE WRONG HEIGHT LAW — rain follows the local vapour pressure, so it falls ~35 % a kilometre, where windward slopes get MORE rain on Earth (Roe 2005); the lift and rain clamps break B23 but do not bind. THE STILLNESS: every belt is active today by construction (ramps ~0.6 mm/yr, plateau tops 0, INFERENCE); the low reading is mainly no uplift on ~98 % of the land and THE SCALE EFFECT (the joint law, calibrated on channel slopes, read on 8 km node falls — with n = 2.2 a slope three times too low reads eleven times too slow; the lawful cure is the law at its own scale, B77, never re-tuning K_lp). RECOMMENDED: the rain by a moisture budget along the wind (Smith & Barstad 2004) on the seasonal cell (Lindzen & Hou 1988), Earth's charter as a test (generator 27, a re-solve, ~3.5–5.5 engineer-weeks by the design's estimate); the present uplift map measured (no world change) and read by B77's landforms. The owner's ruling owed.
- 2026-10-11 — RULING B78: the rain's cure WAITS (the owner: "Later") — the landforms first; the rain belt's unnormalised share, the missing seasonal circulation, the height law and the rain and lift clamps stay REGISTERED defects until the discussion after the landforms' first pictures.
- 2026-10-11 — THE LANDFORMS DESIGN WRITTEN (ruling B77 item 2; `docs/investigation/2026-10-11/landforms_by_law_design.md`, 795 lines, not yet reviewed): seven families from the five references (F1 alpine ridges and peaks, F2 dissected hills, F3 gorges and canyons, F4 rock control — cliffs, mesas, buttes, towers, F5 valley floors, corridors, lakes, F6 plains with scattered rocks, F7 snow and ice forms); THE DRAINAGE LADDER after Dendry (Gaillard et al. 2019) — the solve's rivers as roots, one seeded anchor per node, finer levels of jittered sources joined to coarser streams at the aridity's junction angle (Seybold et al. 2017), the stream law's analytic bed profile, Roering's hillslope sides, the cliff law and the bed walk for walls, mesas and towers, the ladder stopping at the law's own valley spacing; no bake, no new data needed (one optional SL6 ask); bench step 1 (the ladder and soil slopes, also on Earth's own 8 km facts as a measurement) and step 2 (the rock beds), then the owner's look, then a 2–4 week build; owner questions Q1–Q6. THREE ADVERSARIAL REVIEWS running (rules and rulings; code, cost and locality; believability against the references).
- 2026-10-11 — THE LANDFORMS DESIGN, REVISION 2 (827 lines; three adversarial reviews — A rules and rulings A1–A22, B code, cost and locality B1–B19, C the look against the references C1–C16 — every finding answered in its §7; the reviews kept in the session's scratchpad). What changed: the ladder CARVES INTO TODAY'S GROUND (`h = max(deposits, min(start + lift, profiles)) + roughness`), so no picture gets smoother and nothing retires before the owner's look; side streams run DOWN the coarser ground (no comb); no water word (the river TREE and the climate only); the ladder draws rungs 0–9 exactly, rung 10 and farther draw today's far ground; tall narrow forms and slots always keep their outline; walls wait for a hand-over measured along the ground's normal; a dry-country family F8 (talus, fans, bajadas); a caps list; the cost 2–15 µs a column on the CPU (today 0.84 µs) — the card and a per-node cache are part of the build. ORDER: bench step 1 the method on EARTH (Taiwan, Oregon, a Colorado Plateau tile with its published layers; 5–8 days) → the owner's look → bench step 2 the home planet's dry country (5–8 days) → the owner's look and B78's rain discussion → bench step 3 → the build (6–10 engineer-weeks, ESTIMATE). OWNER QUESTIONS Q1–Q10 (§0).
- 2026-10-11 — RULING B79: Q1 Earth as a measuring stick YES; Q3 the law's own water ships (SL6 yes, one byte a node, a re-solve when built); Q10 the river tree is lawful; Q4 nothing retires before the owner's look. BENCH STEP 1 (the method on Earth) STARTS.
- 2026-10-11 — BENCH STEP 1 PART 1 MEASURED (`crates/bins/examples/landforms_bench.rs`, a new bench only; the drainage ladder in floats on Earth's own 8 km facts — the node means, the routing, the law's water, one published rain per tile: Taiwan 2 502 mm, Oregon 1 778 mm; pictures in the session scratchpad's `landforms_bench1/`). THE LADDER IS NOT BELIEVABLE YET: straight valleys 43.5 % / 80.4 % on Taiwan (256 m whole / 32 m window; Earth 2.9 / 7.6 %) and 27.8 / 83.6 % on Oregon (Earth 1.5 / 11.1 %); the junction angles 35–46° against Earth's 66–81°; the valley spacing 2–6.7 km against Earth's 0.7–3.8 km; THE PICTURES show smooth plateaus (the 8 km start shows on 86 % of Taiwan's and 66 % of Oregon's columns) cut by thin V-channels with fishbone combs of straight gullies; Earth is rough and dissected everywhere. Causes found: the ladder stops far above the law's own spacing on most ground (routes end in the smooth start's hollows — 28 % of the 512 m routes on Taiwan); a route down a trunk's cone-shaped wall runs straight (the comb cure fails there); on Oregon the joint law read at 8 km gives a median 0.005 mm/yr, so λ 1.8 km (the scale effect again). Right: every node's mean exact (G-MEAN 0), the lean and the bearing spread near Earth's; c_λ for n = 2.2 solved at 11.3 l_c. Cost 2.0–2.6 µs a column (a splatted raster on 12 threads). The owner's decision owed on the way on.
- 2026-10-11 — THE GRID EROSION ON EARTH WITH EARTH'S OWN RISE (the owner's choice "Test grid erosion on Earth"; `erosion_bench --earth-erode … --uplift-um`, pictures in the session scratchpad's `earth_erode/` and `earth_th/`): FAILED THE LOOK on Taiwan (5 mm/yr) and Oregon (0.15 mm/yr). MEASURED: (1) the explicit hillslope step blew up under a strong rise (Taiwan's mean −48.6 km) — a bench defect, cured by the exact threshold law at 35° (Burbank et al. 1996), after which every run is stable; (2) the threshold sweep on the eight-neighbour grid makes eight-sided cones — flat facets at 0°/45°, the lean 46–51 % against Earth's 22–23 %; (3) the basement's rock makes the ground far too high (Taiwan's steady state 2 921 m mean against Earth's 445 m; Oregon still rising at 2 497 m against 285 m), so every slope stands at the threshold; (4) a rough start (the older-landscape law below the node) halves the straight lines (47 → 32 %, 46 → 19 %; Earth 3–4 %). THE OWNER: "Clearly you are doing something wrong." THE SELF-REVIEW: a home-made erosion model was grown piece by piece and tested on hard cases before it reproduced any published model's own figure, so each run showed a defect of the bench, not a fact of the terrain; every start was the smooth 8 km surface; the strictest constants were held before any believable picture existed. The owner's direction owed.
- 2026-10-11 — THE OWNER'S ELEVEN SOURCES CHECKED (three read-only agents; code, licence and pictures; clones outside the repository under `/private/tmp/claude-501/terrain_repo_eval/`). TAKE: fastlem (TadaTeruki, MPL-2.0 — link unmodified, or re-implement from the papers): the stream law's steady state (Steer 2021 τ form) on IRREGULAR points (relaxed random sites, Voronoi areas) with an uplift per point — its pictures show branching valleys at every angle, no grid lean, no comb, the defect every grid method here and in five of the sources keeps; two defects to fix (n fixed at 1; U·τ wrong under a varying uplift; pits joined by edge length, not spill height). spacesim (MIT): monthly insolation for any tilt + a seasonal energy-balance model + moisture transport — the structure for B78's rain cure, its ±20° ITCZ clamp, fixed 30°/60° cells and knobs replaced by laws. IDEAS ONLY: Ymir (all rights reserved; its measurements: the comb is the Smith–Bretherton rill instability, cured by MFD for the incision's area; Schott 2024 amplification does nothing at kilometre cells; points to Schott's MIT StreamPowerErosion/MultiScaleErosion), SideStep (no licence; the uplift rate from crust thickening by Airy on a sphere), plate-tectonics-rust (LGPL; plates grow around continents). NOTHING: platec-rs, planet-gen (no licence file), worldgen, TerraForge, planetsfactory (repository gone), minos. THE ROOT, now named: the regular grid under every erosion method below 8 km.
- 2026-10-11 — THE FIRST BELIEVABLE MAP (the owner: "use whatever you can, show me the pictures"; `erosion_bench --lem-earth FILE --rain-mm R` and `--lem` with `--artifact`; fastlem 0.1.4 linked UNMODIFIED in the bench only for its point graph, our own steady state of the joint law on it: `S = (U/(K_lp·Q))^(1/2.2)` capped by the 35° threshold law, the tree re-found from the heights, each node's uplift solved so the fine mean equals the node's own; pairs in the session scratchpad's `lem/PAIR_*.png`; `pair_png` joins two pictures). MEASURED against Earth at 128 m: Taiwan straight lines 10.3 % (Earth 3.1 %), stripes 0.62/0.60/0.83 (0.55/0.65/0.81), lean 22.1 % (22.0 %), land mean 556 m (542 m), highest 3 626 m (3 902 m); Oregon 7.3 % (4.3 %), 1.31/1.32/1.67 (1.14/1.12/1.49), lean 21.8 % (22.8 %), mean 296 m (285 m); the home belt's plateau (12 × 12 nodes at 2.5–3.2 km, rain 79–111 mm/yr) dissected everywhere against today's smooth 8 km field (straight 11.6 % against 58.6 %). 85–95 s a 98 km square on one core. SEEN DEFECTS: the 8 km node squares show (the per-node uplift solve), the texture is uniform (feather-shaped side valleys; on the dry home belt every slope stands at the threshold), no flat valley floors and no structural grain; the tree does not settle in 60 passes. The owner's look owed.
- 2026-10-11 — B80 STEP 1 (the bench): THE 8 KM SQUARES CURED — the cause was the uplift's read: any read made row by row and column by column (bilinear, then Catmull-Rom even in ln U) draws one low node as a rounded SQUARE aligned to the lattice; now ln U is read with a Gaussian weight by distance to each node centre (σ 0.7 node), and Oregon's low node is a round lowland. THE VIEW AT EYE HEIGHT built (`mod view`: a ray-marched picture at true scale, one sun with its cast shadow, the sky's light, haze, a paint by slope; two cameras by a stated rule — 60 m over the lowest ground 12 km from the highest land, and 1.5 km up 30 km away — each over its own raster's ground). SEEN: from 1.5 km Taiwan made and Earth both read as a mountain land (the made one steeper, most slopes at the 35° threshold); at 60 m both are smooth like clay, Earth's 128 m means too — a valley view needs step 2's finer ground. Faint straight lines remain along some node-centre rows (the first tree from the smooth start; a rough start is the candidate cure); the tree still changes 35–514 receivers after 60 passes. Readings unchanged within noise (Taiwan straight 10.2 %, lean 21.9 %; Oregon 7.0 %, 22.6 %). Pairs in the session scratchpad's `lem3/PAIR*.png`.
- 2026-10-11 — B80 STEP 2 FIRST TRY (the owner: "Go"): THE FINE WINDOW (`lem::refine`: an 8 km window ahead of the valley camera solved again on 250 000 points 16 m apart inside the 128 m solve; its edge points outlets at the coarse ground's height; every coarse river flowing in handed to the fine point nearest its receiver — 50–102 rivers, 2·10⁶–2.5·10⁸ m³/yr; the coarse solve's own uplift; ~3 s a window) and the view through it (`view::layered`, a 500 m blend). FAILED THE LOOK: Oregon's window holds valleys every 200–300 m but every slope one even "feather" shape (the valleys as dense as the points allow); Taiwan's window holds flat 35° faces between valleys ~1 km apart. A stated rock scatter (the erodibility × exp(σ·g), σ = ln 4 / 2, ASSUMED) changed little (the slope moves by its 2.2nd root). THE CAUSE NAMED: no hillslope process sets the valley spacing and rounds the ridges (Perron et al. 2008/2009), no colluvial regime on steep small catchments (Stock & Dietrich 2003). NEXT: a read-only check of the proven multi-scale methods (Schott et al. 2023/2024, fastscapelib, Landlab's diffusers) before any build (the lesson of B80). Pairs in the session scratchpad's `lem5/PAIR_*fine*.png`.
- 2026-10-11 — B80 STEP 2: THE FINE GROUND WORKS ON EARTH (the proven scheme after a read-only check of Schott et al. 2023/2024, fastscapelib and Landlab: FastScape's operator splitting — rise, the flow tree, the joint law implicit by Newton, the threshold law at S_c, then soil creep implicit over the Voronoi faces with cotangent weights, `k = D·(1 + r² + … + r^18)` in Ganti et al. 2012's finite series of Roering et al. 1999's law, r held at S_c on a link past it (a fixed edge point may stand steeper than the landslides reach), D 0.003 m²/yr and S_c 1.25 the game's own; 400 steps over four response times; one factor on U keeps the window's mean on the coarse ground's; `lem::relax`). THE FIRST TRY SMOOTHED EVERYTHING: the coarse solve fixes only U over K, and with the basement's K its U was 0.004 mm/yr, so creep won (Perron's ℓc 162 m). THE CAUSE: the valley spacing reads the ABSOLUTE rise (ℓc ∝ (D/U)^(n/(n+2)) at a fixed U/K). With each place's measured rise (`--uplift-um`: Oregon 0.15 mm/yr → K × 33.8, ℓc 26 m; Taiwan 5 mm/yr → K × 9.6, ℓc 12 m, run at 8 m points in a 4 km window) both windows are stable, within 15–18 m of the coarse mean, ~100–125 s each on one core; THE PICTURES: Oregon's rounded ridges, branching valleys and hollows at the heads beside Earth's 30 m map of the same window; Taiwan's sharp ridges with spurs and textured steep faces. Earth still varies more in valley size. Two defects met and cured on the way: the Ganti series exploded past S_c under fixed edge points (NaN; cured as above), and the solver's guard. THE HOME PLANET: its coarse U is 0.002 mm/yr and the macro world states no rise — its fine ground needs the macro solve's own present rise (the "still world" of the macro study) before it can be judged. Pairs in the session scratchpad's `lem8/PAIR*.png`.
- 2026-10-11 — THE HOME PLANET'S PRESENT RISE MEASURED (the owner: "Proceed"; the macro study's recommendation 2a, no world change; `erosion_bench --rise-map`, `present_rise`: the seed's first land, the belts' law, each node's even share over the age plus each wedge's rise over the last million years; the eroded rock's rebound NOT counted; 177 s on the cores): of 1 990 130 land nodes 3.51 % rise, 1.52 % faster than 0.01 mm/yr, 1.37 % faster than 0.1, 0.35 % faster than 0.5; the median 0, the 99th percentile 0.185 mm/yr, the fastest 4.19 mm/yr — an active range near the equator (face 3 around (185, 555), ~3° S 121° W) at 300–800 mm of rain, a Taiwan-like rise on a semi-arid belt. The fine window's rise now reads this map (`--lem-at F,I,J` centres the region on a node; the window's rise is the mean over the nodes it covers; a stated zero is a still place).
- 2026-10-11 — THE HOME PLANET'S ACTIVE BELT, MADE (`--lem --lem-at 3,184,556`, 12 × 12 nodes at 257–4 124 m, rain 151–959 mm/yr, the region's present rise mean 1.93 mm/yr, 105 of 144 nodes rising, the fastest 4.13): at 128 m a real mountain region — branching valleys and sharp ridges over 98 km (straight lines 10.3 %, lean 21.9 %, land mean 2 010 m, highest 6 119 m); from 1.5 km a dry massif with ridges and spurs, where today's 8 km field draws one smooth hump. The fine windows (the solve's present rise 3.28–3.40 mm/yr, U and K × 3.0–7.7; ℓc 24–30 m): the 4 km window at 8 m settled within 3 m of its mean; the 8 km window at 16 m still moved 0.77 m a step after 400 steps (800 given in the rerun); the steep faces stand near the creep law's S_c (51°). The close views were framed into a slope; the close camera now stands 40 m over the window's highest ground and looks across it. Pairs in the session scratchpad's `lem9/PAIR*.png`.
- 2026-10-11 — THE HOME BELT AT EYE HEIGHT (the close camera 40 m over the window's highest ground, looking across it; the renderer now reads each raster by Catmull-Rom and steps the slope at each layer's own cell — the stepped facets in the middle distance were the renderer's linear read of the 128 m layer, not the ground; each run stores its scene and `--view SCENE --out PNG [--cam …]` renders it again with no solve): two summit views (`lem11/home_belt8_generated_view_valley_fine.png`, the 4 km window at 8 m; `lem11/home_belt16_…`, the 8 km window at 16 m, still 173 m over its mean after 800 steps) show a dry mountain range — ridges, spurs, branching valleys, haze — made only from the home planet's own laws (the solve's heights, its present rise, its rain). The owner's look owed.
- 2026-10-11 — B80 STEP 3: THE WAY INTO THE GAME DESIGNED (`docs/investigation/2026-10-11/fine_ground_way_in_design.md`, revision 1, three read-only reviews running; the owner: "Proceed with step3 … make sure you have ground rules and laws in your context … especially one where realm compute and draw itself. We need very performant, robust and reliable solution", and mid-design: "Current rungs and all mechanic works quite good now (but not very performant). If we can simply change the terrain generation algos, that would be good enough. If we can optimize without compromising quality, that would be even better."). THE SHAPE: the planet's own shard solves its ground in tiles at two levels (L1 points 128 m, tiles of 8 × 8 nodes; L2 points 16 m, tiles of one node), each tile a pure function of the seed, the charter, the artifact and the fine version, reading only the coarser level (order-free, host-free), held to the coarser means (one shape at every distance), stored once in the realm's store, shipped through the artifact's own tile path (two new bulk kinds — an SL6 ask); the rungs, the ladder, the crossfade, the arrival, the bounded ask and the ship's paths stay as they are; only the column's height source changes (the finest held tile + the recipe's detail under its cell), expected FASTER than today's octave sums. Seven owner questions (Q1 the tile solve vs B77's "no bake"; Q2 where it runs; Q3 SL6; Q4 the idle pre-solve; Q5 the first visit; Q6 a tile under a standing occupant; Q7 the band).
- 2026-10-11 — THE WAY-IN DESIGN, REVISION 2 (463 lines; three adversarial reviews — A the rules: 1 blocking, 10 important; B speed and robustness: 4 blocking, 9 important; C the code: 3 blocking, 8 important — every finding answered in its §10). The changes: (1) THE WAITING RULE — a chunk that reads a fine level waits until its tiles are LIVE and the coarser rung stands, today's own rule for the artifact (the fallback to the octaves made the shape a function of state); (2) A MEAN PYRAMID per tile — rung r reads the 2^r m level, so a swap or an arrival refines and never contradicts; (3) ONE FINE STEP BOUND per rung pair and one band bound per body, measured before the build (P-SWITCH, P-BAND; Q7); (4) FIXED-BLOCK SUMS (today's ranges are cut by the thread count); (5) THE SEAM as a solved buffer, the coarser rivers as the only rim outlets, and a MINIMUM-ERROR CUT (a crossfade ghosts every valley); (6) the mean hold as ONE LINEAR SOLVE, the tree's cycle detected (no loop without an end); (7) NO L2 WHERE NOTHING RISES (−96 % of L2 jobs), no fluvial level without water; (8) honest facts — no octave under 48.8 m exists, so the ground under 16 m is the raster's smooth curve until a law level L3; 32 KB parts paced by bytes; hulls as the planet's occupied children queue solves; path B never queues; the input digest in every key. Eight owner questions (Q1–Q8). Nothing built.
- 2026-10-11 — RULING B81 (the owner: "Let's accept recommendations if they are not breaking ground rules and laws and if we don't build seams — all our solutions should be generic and reusable"): the eight recommendations ACCEPTED (Q1 amends B77 — the tile solve below 8 km, no noise under the finest level; Q8 amends F2; Q3 SL6 yes); the design's REVISION 3 (498 lines): one generic tile machinery for every level, body and landform family (§0.2); every place two pieces of ground meet listed with its one treatment (§3.7a); three seam sources removed (the far levels now from the stitched ground; the rising region fades by the law; the coast's outlets take the sea floor's own heights); G-SEAM BLOCKING. NEXT: B0 on the bench, the decisive test first — two neighbour tiles solved apart and stitched, beside one joint solve.
- 2026-10-11 — B0's FIRST SEAM TEST (G-SEAM, blocking; `erosion_bench --seam-test --lem-at 3,184,556`; the home belt, two neighbour L2 tiles at 16 m solved apart with 1 km buffers on the SAME global cell points, closed rims except the coarser rivers' crossings, the rise and the erodibility from ONE region field, no mean hold; stitched by the minimum-error cut; beside ONE joint solve of both): THE STRUCTURE AGREES (the same ridges and valleys in both maps) BUT G-SEAM FAILS — the step the cut must hide is 28 m at the median and 133 m at the 99th percentile, the cut runs to the edge of its band (±0.5 km) finding no agreement, the slope break across the cut 3.20 against the joint's 2.20 at the same places (the interior 2.32); the pits equal (12.8 a km² near the cut in both); the stitched pair lies 149 m (mean) and 1 048 m (99th) from the joint — without the mean hold a tile's height level follows its own domain. AND THE COST IS UNBEARABLE (the owner: "15 minutes per tile is unbearable"): 1 055 s and 936 s a tile of 409 600 points, 1 941 s the joint of 737 280. NEXT: the steady form in one tree solve (the creep's own steady slope beside the river law's, Roering et al. 2007) and the mean hold, then the seam test again in minutes. Pictures in the session scratchpad's `seam1/`.
- 2026-10-11 — B0: G-SEAM PASSES AND A TILE TAKES 12 s, NOT 15 min (the owner: "15 minutes per tile is unbearable"; "Go"). THE FAST FORM (`--lem-steady`): ONE tree solve, each point over its receiver by the LOWER of the joint law's steady slope and the creep law's own steady slope (Roering et al. 2007: `S = S_c²(√(D² + (2Uℓ/S_c)²) − D)/(2Uℓ)`, ℓ the area over the contour width), capped by `S_c`; THE MEAN HOLD (`--lem-hold`) on each domain; THE SHARED AREA (`--lem-mfd`: the slope laws read the area and the water spread over every lower neighbour by the slope to the power 1.1, Freeman 1991 — the comb's cure Ymir measured; the heights still sum along the tree). MEASURED on the home belt (two 8 km tiles at 16 m solved apart, 409 600 points each, against one joint solve of 737 280): 7.6–7.8 s a tile with the hold over 128 m cells (−99 %: 1 055 → 7.8 s), the step at the cut 0.39 m median / 7.4 m 99th (was 28 / 133 m), the slope break across the cut 1.47 against the joint's 1.48 at the same places — BUT THE HOLD OVER 128 m CELLS PRINTED A FAINT GRID and the single-direction area drew PARALLEL STREAKS on the slopes; THE CURES: the hold over 512 m cells (the rungs read the means of ONE drawn surface, so the 128 m step left is under a pixel where those rungs draw) and the shared area — 11.5–11.8 s a tile (the tree's receivers still changing 32 417 → 201), the step 0.85 / 16.9 m, the slope break 2.68 against the joint's 2.49 at the same places (the cut follows ridges), the pits equal (9.5 against 9.7 a km²), NO SEAM SEEN in the maps, the enlarged seam or the views; and the fast form looks BETTER than the 15-minute relaxation (rounded, varied slopes against planar threshold facets), a few soft blurred patches left. Pairs in the session scratchpad's `seam3/PAIR*.png`; `crop_png` enlarges a piece.
- 2026-10-11 — THE OWNER CHOSE THE BENCH FIRST (order B: "I agree with your plan here"): (1) the soft blurred patches' cause; (2) the seam where four tiles meet and the seam at the 128 m level; (3) more speed — the point graph faster, one tile per core of the share, measured under the float fence; (4) the point sets, the tile bytes, the two height bounds; (5) the pictures of a plain and the belt for the owner's look; then the build in the game. NOTHING OF THE FINE GROUND IS IN THE GAME YET (the owner asked; answered: the bench only; the game draws the 8 km field and the octaves).
- 2026-10-11 — B0 STEP 1 DONE: THE SOFT BLURRED PATCHES WERE THE MEAN HOLD'S CORRECTION (measured: gone without the hold; the hold over 512 m and 1 km cells still shows them, over 2 km cells — a quarter of a node — none). THE HOLD READS 2 km CELLS: the ground as clean as with no hold; the seam still unseen (the step at the cut 1.40 m median / 41 m 99th; the slope break across the cut 1.92 against the one-piece ground's 1.68 at the same places and 2.29 inside a tile; the long ridge along the cut's south half stands in the one-piece solve too — a real divide). NEXT step 2a: four tiles at one corner, stitched by ONE generic rule (rows along their vertical cuts in tile order, then the rows along the horizontal cut), against one solve of all four.
- 2026-10-11 — B0 STEP 2a DONE: FOUR TILES AT ONE CORNER, NO SEAM (`--seam-test --seam-corner`; the one generic stitch `stitch_v`/`stitch_h`: each row of tiles along its vertical cuts in tile order, then the rows along the horizontal cut; against ONE solve of all four, 1.64 M points in 56 s). MEASURED: with 1 km buffers the corner FAILED (the slope break along the cuts 3.18 against the one-piece ground's 1.86 at the same places; a long double trench where the cut ran along an east–west valley the two halves placed apart — each tile's closed rim shapes the drainage near it); with 2 km buffers and the cut free over ±1 km the trench went (3.11 against 2.30) but two tiny marks stayed where the cuts cross (the blend across a cut only 3 cells); with an 8-cell blend (128 m) the slope break is 2.31 against 2.30 — THE SAME — and the corner as clean as the one-piece ground. THE RULE: a 2 km buffer, the cut free over half of it, an 8-cell blend, the hold over 2 km cells; a tile of 590 000 points in ~17 s on one core. NEXT step 2b: the seam at the 128 m level.
- 2026-10-11 — B0 STEP 2b DONE: THE SEAM AT THE 128 m LEVEL, NO SEAM (`--seam-l1 [--lem-hold]`; two neighbour tiles of 8 × 8 macro nodes (65.5 km) with a 2-node buffer on the global one-point-a-cell lattice at 128 m, closed rims except where a macro river crosses (its water handed in where it enters), each node's own mean held, the one stitch with the cut free over one node and an 8-cell blend, against ONE solve of both; 590 000 points a tile in ~65 s on one core). MEASURED: (1) A DEFECT IN MY OUTLET RULE, CURED: a river leaving through a node corner left at the smooth 8 km field's height there (1 049 m: the field mixed a 2 745 m wall into a 406 m valley's corner), so the valley could not drain below it; NOW a river leaves at the lower of its link's two node means (a property of the link, the same for both tiles). (2) THE ITERATED HOLD (ten rounds of the rise) DOES NOT CONVERGE at 128 m: the worst node 0.9–1.3 km off, because at a few places the 8 km world stands steeper than 35° threshold slopes allow (a cone at 35° over one node stands only ~1.8 km over its lowest edge on average; these nodes stand up to 2.4 km over their neighbours; 75–92 % of their points already on the threshold). WITH THE 16 m TILES' ADDITIVE HOLD after the rounds (cells = the 8 km nodes, σ half a node, 34–40 rounds, ~2 s): every node within 0.24 m; its cost 0.8–3.0 % of the points over 40°, 0.14–0.37 % over 45°, 481–1 146 pits in 0.6–1 M points. (3) THE SEAM: the slope break across the cut, 99th, 1.253 stitched against 1.275 one-piece at the same places; the pits the same near the cut and away; the stitched ground differs from the one-piece ground by 245 m on average (the 99th 1 421 m) with every node mean exact — the valleys inside each node run elsewhere (each tile's closed rim leads its rivers), a different lawful ground, not a seam; the long curved lines in both maps are the main ridges. ★ THE BENCH STILL DIFFERS FROM THE ACCEPTED DESIGN (rev 3) IN TWO PLACES, both for step 3: the threshold at 128 m is S_c = 1.25 (A6; the bench still uses tan 35°), and the 128 m hold is ONE LINEAR LEAST-SQUARES SOLVE ON A FIXED TREE (B-B4; the bench iterates ten rounds with a clamp, then the additive hold). NEXT step 3: speed (the linear hold, the tree passes stopped on a repeat, the point graph, one tile per core, the fence's powers).
- 2026-10-11 — B0 STEP 3 (SPEED), FIRST PART, on the belt stand (`--seam-l1`, one core of the M4 Pro, platform floats). MEASURED: (1) THE DESIGN'S LINEAR HOLD (§3.3, one non-negative least-squares solve a tree, review B-B4) IS REFUTED — at tan 35° 30 trees with no repeat, the worst node 1 250 m off, 69 % of the links on the threshold, 6 min a tile; at S_c 1.25 the same and 52 % of the points over 45°: a LINEAR blend of the nodes' V cannot make a deep valley node between high nodes (at a node's centre its own weight is a third). B80's rounds of the rise stay. (2) THE ONE LOOP (the rise updated after every tree pass) does not settle: river captures switch whole basins between outlets, the heights jump hundreds of metres, and it diverges at pass 340. (3) WHAT IS ADOPTED IN THE BENCH, each kept only where the readings and the pictures match the ten-round reference: THE LINEAR-TIME TREE (each point to its steepest LOWER neighbour, the order a walk up the donors; on ground with no pit the flood's own receiver; any pit falls back to the flood — 599 of 600 passes fast; the ties now by exact heights, not the flood's 1/4 096 m keys, so not the same bytes, the same readings); THE COARSE START (the same rounds first on the 512 m cell points, 1.0 s, then the 128 m rounds from their rises and heights: round 1 at a median residual of 165 m, where the cold start needs six rounds); THREE ROUNDS whose passes stop when no node mean moves more than 5 m (passes 60, 11, 7); THE HOLD'S WEIGHTS BUILT ONCE (σ half a node, reaching 2.5 nodes; 2.5 s → 0.4 s). ⇒ ONE 128 m TILE (590 000 points) 65 s → 5.2 s on one core (the design's target 5 s); over 40° 1.0 %, over 45° 0.18 %, ~620 pits (the reference 0.82 %, 0.14 %, 478). The 16 m tile 16.9 s → 12.3 s (the fast tree; the target 20 s), its seam still passing (the slope break 2.28 stitched against 2.52 one-piece). ONE TILE A CORE: 7 tiles at once 12.4 s of wall time, each tile 5.3–12.4 s (the slow ones settle more slowly); a queue would give ~0.9 tiles a second on 7 cores (~0.5 on 4; the design asks 0.8 on 4). (4) THE GAUSSIAN READS' WINDOW was asymmetric (two nodes behind, three ahead: a node dropped out at weight 0.017 each time a point crossed a node centre); now symmetric, 3.5 nodes for σ 0.7 — a correct cure, but NOT the cause of the straight lines below. (5) A DEFECT FOUND: STRAIGHT VALLEYS FROM THE 8 km GRID — a 40 km straight north–south valley on the belt stand runs exactly along a node column's centre line: in the 8 km world a large river (1.0 × 10⁷ m³/yr) runs north along that column for several nodes, enters the tile through its south rim at 5.50 nodes, and each node's own mean holds the fine valley inside that column. A seeded displacement of the macro reads (≤ 0.54 node, a wavelength of one node; `--l1-warp`) moves it off the centre line and bends it gently, but a long straight valley stays: THE CURE BELONGS TO THE 8 km WORLD (its rivers along the grid; B58's Rho8 did not remove them all); the displacement stays OFF (a new element, the owner's word owed). (6) S_c AT 128 m: the design's one value (1.25, A6) gives 52 % of the points over 45° (cliffs everywhere); tan 35° gives 0.18 % — a slope averaged over a 128 m link is gentler than a 16 m one (Burbank et al. 1996 read ~32–35° on 90 m relief), so ONE VALUE AT BOTH LEVELS is refuted by measurement; the owner's word owed. NEXT: the fence's cost (P-COST), the slow tiles' cause, then step 4.
- 2026-10-11 — B82 RULED (the owner: "Agree, let's try"): tan 35° at 128 m and S_c 1.25 at 16 m (amends A6); the straight valleys an 8 km world defect cured with the rain (generator 27), the displacement OFF; the 128 m hold is B80's rounds (amends §3.3). NEXT: the slow tiles' cause, P-COST, step 4.
- 2026-10-11 — B0 STEP 3, THE SLOW TILES (B82 item 4). MEASURED on the rough tile (origin 8,4: 180 passes against 99 on a gentle one): the passes do NOT go round a cycle (no flow tree repeats in a round) and near-ties are not the cause (a tie tolerance of 0.1 % / 1 %: passes 60,60,13 / 60,60,60) — the rough ground keeps reorganising by real slope differences (each pass ~60 % of the points move over 0.25 m, the 99th ~80 m); the tolerance stays OFF. So THE PASS WAS MADE CHEAPER, each change proved BYTE FOR BYTE (the heights' digest 4b3991a4c80d703f unchanged): the graph in flat arrays (the tree 6.3 → 4.3 s), the neighbour scan with selects in place of branches (the scan 3.4 → 1.3 s); reused per-pass lists and a slope cache gave nothing measurable (the cache removed). ⇒ the rough tile 10.1 → 5.8 s; ONE TILE A CORE: 4 tiles at once 6.6 s of wall time (each 3.3–6.6 s), 7 tiles 7.4 s (each 3.6–7.4 s) — with a queue ~0.9 tiles a second on 4 cores (the design asks 0.8) and ~1.3 on 7. A pass now: the tree 14 ms (scan 6.8, donors 2.6, order 3.9), the water 1.6 ms, the heights 5.9 ms (one power a point). NEXT: P-COST (the heights' power under the fence).
- 2026-10-11 — B0 STEP 3, P-COST (the heights' power `x^(1/2.2)` under the fence; `--power-error`, `--l1-power 0|1|2`). MEASURED on 2 M values over the law's range (1e-14 … 1e4): the platform's power 5.4 ns a call; THE FENCE'S OWN `Gf::powf` 14.8 ns (2.7×, not the design's feared 5×), worst relative error 8.3 × 10⁻¹⁵; THE FINE POWER (the fence's own `ln`/`exp` series with each division by a whole number replaced by a multiplication by its reciprocal written once as a constant — add, multiply, one division, a floor, bit patterns: one answer on every target) 4.2 ns, worst 8.3 × 10⁻¹⁵. On the rough 128 m tile: 5.8 s platform, 6.6 s the fence's powf, 6.2 s the fine power — THE SAME READINGS in all three (over 40° 3.50 %, over 45° 0.33 %, 1 045 pits, the worst node 1 062 m; the digests differ in the last bits only). ⇒ the fence costs ~+7 % a tile with the fine power. Still to fence in the build (each small): the rise's Gaussian read and the hold's kernel (`exp`, ~0.2 s a tile), the rounds' `ln`/`powf` per node, `powi(2)` → `x·x`; one tile on one core is single-threaded, so its bytes cannot depend on the core count; the cross-host check (P-SAME, aarch64 against x86-64) waits for the build's gate. STEP 3 DONE on the bench: the 128 m tile 65 → 3.3–6.6 s on one core (4 at once: ~0.9 tiles a second), the 16 m tile 16.9 → 12.3 s, the fence +7 %. NEXT step 4: the point sets, the tile bytes (P-SIZE), the two height bounds (P-SWITCH, P-BAND).
- 2026-10-11 — B0 STEP 4, THE PLAIN STAND AND THE POINT SETS. THE PLAIN STAND by a stated rule on the stored world (`--find-plain`): among 20 × 20-node windows all of land, mean 200–800 m over the sea, no node rising faster than 0.05 mm/yr, the window of the MEDIAN relief (the least-relief window was a flat lake level, 0 m — not a plain): 9 237 windows pass, relief 107 / 266 / 548 m (10th/50th/90th) → face 3, node (202, 146), mean 319 m, relief 266 m. THE POINT SETS (`--point-set 0|1|2|3`, one 128 m tile each, B82's settings): 0 today's hashed point a cell (≤ 0.45 cell from its centre), 1 the full jitter, 2 THE HASHED POISSON-DISK (Matérn's type II: four hashed candidates a cell, kept unless a higher hashed priority stands within r = cell/√π — one point a cell on average, 604 514 points against 589 824 cells; local, so the same points in every tile), 3 B80's relaxed random set (a reference, not tile-safe). THE LEAN ~22 % in all four on both stands (none). THE STRAIGHT SHARE (valley cells whose next 16 cells stay within one cell of a line): belt 8.7 / 7.4 / 7.1 / 7.1 %, plain 13.2 / 13.4 / 12.4 / 12.3 % — THE POISSON-DISK MATCHES THE RELAXED REFERENCE on both stands; the pictures alike, the Poisson-disk side a little less regular. Recommended: set 2 (the owner chooses at the step-5 look).
- 2026-10-11 — B0 STEP 4, P-SIZE (the tile bytes; each level coded and DECODED BACK EXACTLY). The near tile ships the tile and HALF its buffer — 640 × 640 samples at L1 and L2 (the measured seam rule's buffer is two nodes at L1 / 2 km at L2, so half of it is 64 samples a side, not the design's 32: +56 % over the tile, not +27 %); the far levels are the tile's 2 × 2 and 4 × 4 means (256² + 128²). THE DESIGN'S CODER (LOCO-I prediction, zigzag, variable-length bytes, zero runs) FAILS the gate on the belt: 634 KB near (1.58 bytes a sample), 145 KB far. THE ADAPTIVE RICE CODER (JPEG-LS's code: the same prediction, the residual's quotient by 2^k in ones and its k low bits, k from the running mean of the residuals' size halved every 64 samples; an escape at a quotient of 8 to a plain 24-bit word, so no sample costs over 4 bytes; within 4 % of the residuals' entropy) PASSES: belt L1 468 KB near (1.17 bytes a sample, 15 parts of 32 KB) and 105 KB far; plain L1 353 / 82 KB; belt L2 (16 m) 347 / 83 KB (the gate ≤ 600 / ≤ 120 KB). Our own code, no library. The coder is the build's choice (design §4.4 amended by measurement).
- 2026-10-11 — B0 STEP 4, P-SWITCH AND P-BAND (`p_switch_band`; each rung's level the box means of 2 × 2 cells of the one under it; the step = a finer sample against the coarser level read bilinearly at its place, over the tile). AT 128 m (L1, tan 35° by B82), the rungs 7 → 13 (the node, exact by the hold): belt max 128 / 168 / 259 / 443 / 594 / 576 m (99th 61 / 111 / 201 / 314 / 416 / 553 m), plain max 67–79 m; the design's bound S_c·0.71·(cell_r + cell_r+1) is 0.75 of the coarser cell at every pair, and the measured max subtends one pixel NEARER than the coarser cell does (rung 8: 118 km against 235 km; rung 12: 545 km against 3 755 km) ⇒ AT L1 THE FINE LEVELS ADD NO CHUNK AT ANY RUNG (the design's worry came from 51°, 1.33 cells), and the tile's own mean pyramid can serve rungs 7–12 (the design said 7–9; the steps from 9 to 13 are sub-pixel at each switch too). P-BAND: the fine ground over / under its node's mean +1 603 / −1 418 m on the belt, +241 / −194 m on the plain; the law's bound at B82's S_c, 0.70 × the node's half-diagonal 5.8 km = ±4.1 km (the design's 14.5 km was at 1.25 over the whole diagonal). ★ A DEFECT FOUND AT 16 m (L2, S_c 1.25): its own rungs step 4 → 5 max 134 m (99th 11 m; the bound 43 m), 5 → 6 max 130 m (99th 23 m; the bound 85 m), and AT THE HAND-OVER TO THE 128 m GROUND (its 64 m means against rung 7) MAX 974 m, 99th 660 m — THE 16 m TILES DO NOT REFINE THE 128 m GROUND (their hold keeps the mean only over 2 km cells; inside them the 16 m solve cuts its own valleys elsewhere), a W16 breach: a pop of up to a kilometre at rung 7's switch. The design's §3.3 asked L2 to hold each L1 cell (by Tobler's smooth mean-keeping correction); the bench's per-128 m-cell Gaussian hold printed a grid, so it was moved to 2 km cells — the wrong cure. NEEDED BEFORE B3 (L2 in the game): the 16 m solve under the 128 m ground's own drainage (the 128 m channels as the 16 m outlets at their heights), then the hold per 128 m cell by Tobler's correction; benched with this same reading. L1 (B2) does not wait for it.
- 2026-10-11 — B83 RULED (the owner: "Agree with the fix if it's performant, seamless and will be equal on BE and client on all devices. Please continue with your plan"): the hashed Poisson-disk points; the 128 m tile serves rungs 7–12; the band ±4.1 km by the law; the adaptive Rice coder; the 16 m fix (under the 128 m drainage, held per 128 m cell) on the three conditions, before B3. NEXT: step 5's pictures, the 16 m fix benched beside.
- 2026-10-11 — B0 STEP 5, THE OWNER'S LOOK PREPARED (`--seam-l1 --step5`: four 128 m tiles, 2 × 2, solved at once one a core and stitched by the one rule, B80's report on the 131 km square against today's 8 km ground; B83's settings: the Poisson-disk points, tan 35°, the coarse start + three rounds settled at 5 m, the fenced fine power). TWO DEFECTS FOUND AND CURED ON THE WAY: (1) A BENCH DEFECT — the 20 × 20-node region dropped every 8 km river link whose receiver lay outside it and summed each node's water only inside it, so a tile at the region's edge had no outlet there: its water ponded at the spill (28 of 144 nodes with their lowest fine point OVER their row, a flat at 763 m over rows of 134–675 m); NOW the region is 22 × 22 with every tile one node in, and each node's water is the 8 km world's own stored discharge (its whole catchment) → 0 (south-east tile) and 2 (west tile, in the outer buffer ring) such nodes. (2) THE ADDITIVE HOLD DUG THE HOLLOWS (the blue ovals in the first belt picture): the law alone leaves 0 pits, the hold left 4 % of the points over 1 m under their spill, 11 109 over 100 m, the deepest 678–1 245 m; a fill-and-hold loop does not converge (40 fills, the last still raising 153 757 points by 539 m), the slope hold steepens 10–22 % of the points over 45°, holding only the inner ring makes it worse. MEASURED WITHOUT THE ADDITIVE HOLD: no pit; each node's mean off its row by at most 1 233 m — 0.15 of a pixel where the rows take over (7 510 km), so the swap is invisible; every rung step still under its coarser cell's pixel distance; the band within ±4.1 km (+2.7 / −2.4 km); THE SEAM between two tiles invisible (the slope break 1.33 against 1.25 inside; the cut cannot be found in the picture). ⇒ RECOMMENDED: THE 128 m LEVEL IS THE LAW ALONE — NO ADDITIVE HOLD (amends B82 item 3 and the design's G-MEAN, which becomes "the swap to the rows under a pixel at its switch"); the owner's word owed. THE PICTURES (`scratchpad/step5_pictures/`): the belt 131 km — the straight share 7.1 % (today's ground 66.0 %), the lean 21.8 % (none 22 %), highest 6 185 m, a massif with ridges and valleys from its summit; the plain — 4.8 % (today 72.0 %), 22.3 %, highest 760 m, dissected rolling country. The near valley view is smooth (128 m has no finer detail: the 16 m level's work, B83). The remaining straight valleys are the 8 km world's rivers along node lines (B82: generator 27).
- 2026-10-11 — B84 RULED (the owner: "Proceed"): the 128 m level is the law alone (no additive hold; amends B82 item 3); G-MEAN becomes the swap to the coarser level under a pixel at its switch, at every level. NEXT: the 16 m fix (B83 item 5).
- 2026-10-11 — B0, THE 16 m FIX (B83 item 5, judged by B84's rule; `--l2-channels --l2-hold-cells`, no 2 km hold). (1) THE 128 m CHANNELS KEPT: a 128 m link is a channel where the 16 m law's own river slope `(U/(K·Q))^(1/2.2)` lies under its creep slope at `ℓ = A/width` (Roering 2007) — 3 555 of 16 434 links on the belt tile; the 16 m points within ¾ spacing of a channel link become outlets at the 128 m ground's height there (4.6 % of the points): the 16 m steps 4 → 5 134 → 17 m, 5 → 6 130 → 32 m, the solve SETTLES (52 passes, none changing) in 7.2 s (was 12.3 s); the hand-over 6 → 7 974 → 501 m, still too high — B82's 51° at 16 m against 35° at 128 m lets the 16 m hillslopes climb higher from the same channels. (2) THE HOLD PER 128 m CELL BY THE SLOPES: on the fixed 16 m tree each link's slope scaled by a factor per 128 m point's own VORONOI cell (irregular — no grid), read with Gaussian weights (σ half a 128 m spacing), half the logarithmic step a sweep, a cell held only with four or more free points and a metre of movable relief; the target the 128 m surface's own mean over the same points. MEASURED on the belt tile: rung 4 → 5 max 41 m (99th 14 m; one pixel at 37.5 km against its 29.3 km switch — 1.3 px at the worst point), 5 → 6 max 42 m (99th 18 m; under), 6 → 7 TO THE 128 m GROUND max 48 m, 99th 28 m (one pixel at 44 km against the 117 km switch — INVISIBLE; was 974 m). THE SEAM: two 16 m tiles and one solve of both AGREE EXACTLY in the overlap (the step the cut hides 0.00 m, stitched against one-piece 0.0 m) — with the channels fixed and the hold per cell, a 16 m height depends only on its own catchment between two channels, so the level is SEAMLESS BY CONSTRUCTION. The tile 13.5 s on one core (the target 20 s; the hold 6 s, its cell lookup still a tree map). The eye view: gullied faces and sharp crests inside the 128 m valleys (`step5_pictures/belt16_view_before_vs_fix.png`; before: smooth walls and a sawtooth crest). OWED in the build: cells whose free points carry no slope drive their factor to absurd values (up to 3 × 10¹⁰; one cell 175 m off in tile B) — such cells must be left to the law; the rung 4 → 5 worst point; the exp/ln under the fence (the fine power); P-SAME.
- 2026-10-11 — THE WAY-IN DESIGN REVISION 4 written (`docs/investigation/2026-10-11/fine_ground_way_in_design.md`, §11 lists every change with its source: B82–B84 and the bench B0); the build starts from it (the owner: "Ok, please proceed. Make sure that ground rules and laws are not broken"). NEXT: B1 (a) the Poisson-disk points on the sphere, then (b) our own spherical Delaunay.
- 2026-10-11 — B1 (a) AND (b) WRITTEN IN THE GENERATOR (`crates/terrain/src/fine/`: `points.rs`, `delaunay.rs`; integers only, no `/` or `%`, the float fence untouched; clippy clean with the tests compiled; THE UNIT TESTS WRITTEN, NOT RUN — B74, the owner's word owed). (a) THE HASHED POISSON-DISK POINTS: four candidates a cell, each a sub-cell of a 2^10 lattice placed by the leaf's `corner_hash`, its direction the recipe's integer bend at the sub-cell count; a candidate dropped by a higher-ranked one within THAT one's own cell's radius, the cell MEASURED by its chords (a nominal radius gave 0.83 points a cell near a face edge); each cell's neighbours stepped from its own face (`vd_seed::seam::across`; the cube corner's diagonal none). BENCH (`--fine-points`, the home planet's 128 m level, 768 × 768 cells): 0.994 points a cell, the closest pair at the radius, 0.58 s; across a face edge every one of 1 559 crossed cells keeps its own set. (b) OUR OWN SPHERICAL DELAUNAY: incremental with Lawson's flips in a Hilbert order, the orientation `det[a b c]` and the in-circle `det[b−a, c−a, d−a]` exact in i128 on the 40-bit directions (no projection: face edges and cube corners are nothing to it), three far vertices 30° out, a point on an edge splits both triangles. BENCH: 586 506 points → 1 172 944 triangles (2.000 a point), neighbours 3–18 (mean 6.000), 0 edges fail the circle test, 2.70 s (the bench library 0.4 s: a float filter before the exact test is the owed speed lever); TWO OVERLAPPING DOMAINS: 21 348 points well inside both, 0 with other neighbours. NEXT: the rounds' damped step measured on the bench (B23: it replaces the ¼–4 clamp), then B1 (c) the fine power in `Gf`.
- 2026-10-11 — B23'S CLAMP REPLACED IN THE 128 m ROUNDS (`--l1-damped`; the design rev 4 §7). The rounds multiplied each node's rise by `(row/mean)^n` CLAMPED to ¼–4; NOW the same ratio with HALF its logarithm a round and no clamp (a node whose mean or row is not over the sea keeps its rise). A first form read the relief over the node's floor and SKIPPED floor-bound nodes: worse (the worst node 3 740 m, 26 floor-bound) — such a node needs a smaller rise to lower its own river. MEASURED on the belt's south-east / west tiles: the swap to the rows 0.17 / 0.10 px at 3 rounds and 0.17 / 0.07 px at 6 (the clamp 0.15 / 0.08 and 0.14 / 0.03), the straight share 7.3 / 6.4 % and 7.6 / 6.5 %, the lean 21.6–22.0 %, 0 pits — 3 AGAINST 6 ROUNDS AGREE within the readings' noise (B39) and every swap stays under a pixel (B84). THE GENERATOR TAKES THE CLAMP-FREE HALF STEP AND THREE ROUNDS.
- 2026-10-11 — B1 (c) AND (d) WRITTEN IN THE GENERATOR (clippy clean, the tests for (d) still to write; nothing run but the bench). (c) THE FINE POWER in `Gf` (`exp_fine`, `ln_fine`, `powf_fine`: the fenced series with the reciprocals as constants; the existing `exp`/`ln` untouched, the 8 km world's bytes depend on them; a unit test against the fenced ones written). (d) `fine/geometry.rs` (the mixed Voronoi area of Meyer et al. 2003 per point, the link lengths, the walk with barycentric weights from the exact orientations — the graph now keeps its triangles' links), `fine/tree.rs` (the linear-time tree with the priority flood as the fallback, keys in 1/4 096 m, ties by index; the water summed down it), `fine/l1.rs` (the domain: 8 × 8 nodes + 2 a side; each point's node, its start on the smooth macro surface by the ladder's own `sample_z`, its Gaussian weights over the nodes near it, its rain over its area; the sea's outlets; each 8 km river that leaves at the lower of its link's two rows, each that enters with the row's whole stored discharge; the coarse start at rung 9 (10 rounds), three rounds at rung 7, each settled at 5 m, the clamp-free half step; the raster of the tile and half its buffer by the walk, in quarter metres). TWO OF MY DEFECTS FOUND BY THE BENCH AND CURED: (1) the recipe's `normalise` holds only for components under one unit — a 2.3-unit mean direction came back 17 units long, so the triangulation's far vertices were nonsense (it then panicked on one tile; it had only been slow on the other: the graph 2.70 → 0.29 s); (2) the river crossings' midpoints were normalised from a two-unit sum — slow (3.6 s a domain) though they still pointed the right way (the same exits chosen). BENCH (`--fine-l1 3,23,69`, the belt stand's tile): 597 575 points, heights 266–6 269 m, the straight share 7.0 %, the lean 21.5 % (the bench's own solve: 7.3 %, 21.6 %), the map like the bench's (no grid, no hollow); 7.4 s on one core (coarse domain 0.08 s, its rounds 0.9 s, the fine domain 1.17 s, the fine rounds ~5 s at 34 ms a pass against the bench's 22 ms — owed). NEXT: (e) the mean pyramid and the cut, (f) the Rice coder and the head, (g) the integer read, then the unit tests (run on the owner's word).
- 2026-10-11 — B1 (e) AND (f) WRITTEN (clippy clean; unit tests written, not run — B74). (f) `fine/coder.rs`: the adaptive Rice code (LOCO-I's median prediction, zigzag, the quotient in ones and k low bits, k from the running mean halved every 64 samples, an escape at 8 to a 24-bit word; integers only, no division); BENCH on the generator's own belt tile: 463 KB (1.16 bytes a sample), decoded back exactly, 10 ms. (e) `fine/stitch.rs`: THE ONE STITCH in integers (the minimum-error cut on squared quarter-metre differences, one column a row, ties west; the 8-cell blend as the smoothstep's exact rational weights `2·s²·(24 − s)` of 4 096; rows by the swapped fields) and THE MEAN PYRAMID from the raster's own integer sums (rounded half up, no rounding carried between levels). BENCH (`--fine-pair 3,23,69`): the belt tile and its east neighbour solved at once (7.4 s), stitched by the generator's cut (it wanders −64…+60 columns), the slope break across the cut 1.34 against 1.39 inside the west tile (99th), no seam in the map. OWED for an UNBOUNDED tiling (a design point, the owner's word owed): the bench's corner order (each tile row's vertical cuts, then the horizontal cut over the stitched rows) runs one shortest path along a whole row of tiles, so a tile's drawn ground would depend on tiles without end; the cure proposed — each cut runs between two FIXED CORNER POINTS, each corner point a pure function of its four tiles, so every drawn cell depends on a bounded neighbourhood and every tile computes it the same; and the SHARD SHIPS THE DRAWN TILE (512² after its cuts + its 2×2 … 32×32 copies) in place of the raw 640² + the cut paths (the client then never stitches: 36 % fewer samples, one drawn surface on every host; the price: a tile is drawn only once its eight neighbours are solved — they are, in the reach's rings).
- 2026-10-11 — B85 RULED (the owner: "Agree with your proposal if we don't sacrifice quality"): the shard ships the finished tile; the corner rule (each edge's cut in two halves, corner point → the edge's midpoint; a corner point from its four tiles, a midpoint from its two); judged against the bench's stitch at a four-tile corner. NEXT: the finished tile in `fine/stitch.rs`.
- 2026-10-11 — B85's CONDITION MET ON THE BENCH. `fine/stitch.rs`: THE CORNER RULE in integers (`half_path`: the least-cost path between two fixed ends, ties to the lower column; `corner_point`: the least sum of the six pairs' squared differences within the band, ties to the lower row then column; `mid_across_columns`/`mid_across_rows`; `tile_cuts`: a tile's sixteen halves from its 3 × 3 raw rasters, one refusal path; `finished_tile`: the cell joined within its row of tiles across the nearer column cut, then across the nearer row cut, each by the 8-cell blend). Clippy clean; five new unit tests written (the halves and their refusals, the corner points and midpoints with ties and a missing tile, nine equal rasters draw their own ground, TWO NEIGHBOURS COMPUTE THE SAME CUT AND CORNERS — every shared line and half compared between a tile and its four neighbours, a band too wide refused), NOT RUN — B74. BENCH (`erosion_bench --fine-corner 3,23,69`, sixteen belt tiles solved in 10 s, a finished tile in 4 ms, the band ±56 = a node less the blend): the corner rule against the bench's two-step stitch — a line's largest slope break across the cuts 1.165 / 1.444 / 1.669 against 1.166 / 1.445 / 1.669 (median / 90th / 99th; inside a tile 1.176 / 1.421 / 1.527 for both), at the four-tile corner 1.304 against 1.307 (a tile's middle 1.278); the step across the finished tiles' own straight edges 9.17 / 52.42 / 78.58 m against the stitched ground's 9.25 / 50.17 / 78.58 m on the same lines (so the two tiles drawn apart agree; the cut band's ground steps a little more than a tile's middle, 7.00 m, in both methods); the pictures side by side show no line at the corner (scratchpad `b85/pair_full.png`, `b85/pair_corner.png`). THE FINISHED TILE through the coder: 303 KB (1.16 bytes a sample) against the raw 463 KB, its five mean levels 115 KB, every level decoded back exactly. The design §3.4, §4.4 and §11 and the ruling's record amended. NEXT: B1 (g) the integer read and the tile book; then the owed items (tiles at a face's edge, the per-pass speed, L2's absurd factors), then B2.
- 2026-10-11 — B1 (g) WRITTEN: THE FINE READ (`fine/read.rs`; clippy clean; tests written, NOT RUN — B74). `FineBook` holds the finished 128 m tiles (the square + its five mean levels, quarter metres over the sea) and answers ONE read for the shard and every client: the surface a chunk at `draw_rung` draws reads level `max(draw_rung − 7, 0)` at the centre of a cell of any rung — the level's samples at their cells' centres (the macro nodes' rule), the sample and the fraction from one shift and one mask, the sixteen samples through the macro field's own Catmull-Rom kernel (`vd_recipe::macro_field::catmull_rom_16`, no new kernel), the sea added back; a column at rung `7 + k` stands on its own sample (the kernel's weights 0, 1, 0, 0: the mean exactly); a sample off the face by the chart's one crossing rule, a cube corner's diagonal region the face's nearest cell. Three answers: Held, Missing (a stencil tile not held: no chunk, the coarser rung stands), Outside (rung 13 up, or a field with no book: today's read). WIRED: `ZField::fine_z` (default Outside, so every field today reads as before — the column's values and refusals unchanged by construction; the pin gate proves it when a run is allowed); `ColumnRead::column` and `height::field_column` take Held with NO noise octave under it (B81 Q1), refuse on Missing. BENCH on the four finished belt tiles (`--fine-corner 3,23,69`): rung 7 gives the rasters back exactly (0 cells differ), rung 12 the means exactly (0 differ), at rung 0 across the tiles' edge the largest 1 m step 0.716 m against 0.889 m away from it, 0.08 µs a read. OWED in B2: the book's place in the client's field and the shard's, the Waiting rule (`field_for`), the band ±4.1 km, which tiles a body solves (the solved tile's sea against an unsolved sea tile's octave-drawn floor: one rule owed before B2 draws them side by side).
- 2026-10-11 — B1's UNIT TESTS ALL WRITTEN (clippy clean with the tests compiled; NOT RUN — B74, the owner's word asked): `fine/read.rs` (the cell centre's sample and fraction, the book's refusals by a lattice whose cells do not nest or are too few, the raster and the means read back exactly and the curve between within a millimetre on a plane, a missing neighbour named, a face edge naming the partner face's tile and a cube corner the face's own, a missized tile refused), the column's and the float read's fine branches (`chunk.rs`, `height.rs`: held ground with no octave, a missing tile makes no chunk), `fine/stitch.rs` (five), `fine/tree.rs` (two), `fine/geometry.rs` (the mixed area on an acute, an obtuse — its obtuse corner in each place — and a flat triangle; the walk on a real triangulation, and outside the hull), `fine/l1.rs` (the class decoding, the rung's shift, and ONE WET-MOON TILE END TO END on the shared test solve, picked by a stated rule). THE TREE'S THREE DEAD BRANCHES REMOVED (a tie rule the sorted lists already keep, an unreachable "walk missed a point" fallback — every receiver stands strictly lower — and the flood's double-pop skip — each point is queued once): the same trees, the corner bench's readings identical to the last digit. THE TEST'S PREMISE BENCHED (`erosion_bench --fine-moon`, release): the wet moon solved in 25.4 s (sea 408 m); the rule picks (NegX, 7, 0), all 64 nodes land, 563 134 points, 3.4 s, passes [60, 60, 20, 9, 3, 5, 3, 6, 2, 4, 5, 2, 3] (the first two coarse rounds use all 60), every face cell held, −0.8 … 80.8 m over the sea.
- 2026-10-11 — THE OWNER: B1's unit tests "Later, start B2" — the tests run together after B2 is built (B74); B2 STARTS (L1 in the game: the fine worker, the store, going live, path A, the one bulk part, the client's book and the waiting rule, the band ±4.1 km; the sea-floor rule at a solved tile's edge brought first).
- 2026-10-11 — B2's SEA RULE (taken under B81's standing word: no rule broken, a seam removed): ON A BODY WHERE L1 APPLIES, EVERY TILE OF THE REACH IS AN L1 TILE — a tile with no land is solved by the same general path (every point an outlet at the smooth macro surface, so each round is one pass) — so no chunk at rungs 0–12 of such a body ever reads the octave-drawn floor and no solved tile meets an unsolved one. WHY: the land solve already stands its sea points on the smooth macro surface with no octave; a sea tile left to today's read would draw the octaves beside it on the dry sea floor (B22): a step at every coastal tile's edge. MEASURED (`erosion_bench --fine-sea`): three all-sea home tiles, 1.33–1.39 s on one core (567 000–575 000 points; a land tile 5–7 s). THE LOOK IT CHANGES: inside the fine reach the dry sea floor is the smooth 8 km surface until the water fill (B22 (4)) or the sea floor's own family (abyssal hills, §3.6) arrives through the same machinery.
- 2026-10-11 — B2's PLAN (from the code map of today's artifact path: the worker, the boot, the redb rows, the source and its emitter, the gateway's undecoded relay and held bulk, the client's receiver, cache and waiting rule). ONE CHANGE AT A TIME: (2.1) THE GENERATOR, both hosts — the tile record states its side; the book's tiles shared by pointer (a held tile is never copied); `FineField` (any macro field + the book: the one field a chunk and the shard's ground read); the tiles a chunk's stencils read (named when it waits); the law where L1 applies (the artifact's sea is not `DRY_M`). (2.2) THE SHARD — the fine worker on the solve's share (`VD_SOLVE_CORES`, one tile a thread), two redb row families (the raw tile the shard keeps for neighbours solved later; the finished record it ships), the queue by its own occupants' tiles nearest first (SL7: its own reasons; SL9: the occupants' short list, never a walk of children), a tile finished once its eight neighbours are raw, the shard's ground read through `FineField` (a tile not finished: the node rows stand, as the client's coarser rung). (2.3) THE SHIP — `BulkMsg::FineTilePart` (B81 Q3: the one approved variant; PROTO_MINOR 37), parts of 32 KB paced beside the artifact's, each session's tiles once, nearest first; the gateway relays it undecoded and holds it for an activating session. (2.4) THE CLIENT — the parts assembled and decoded into the book, `field_for` waits for the chunk's fine tiles at rungs 0–12 on such a body, the drawn-surface read through `FineField`, the acknowledgement (B81 Q3). (2.5) THE BAND ±4.1 km on such a body (B83 item 3). (2.6) THE OWNER'S LOOK at the belt stand (the window asked first). BEFORE B2 CLOSES (B81, G-SEAM blocking): the cut between two faces found in ONE stated chart, and a part tile at a face's far edge (the home moon's 68 nodes).
- 2026-10-11 — B2 (2.1–2.5) WRITTEN, lint-clean per crate (the workspace's whole lint running; NOTHING RUN — B74, the tests after B2 on the owner's word). (2.1) the generator: the record states its side; the book shares each tile by pointer and is made from the head's numbers; `FineField` (any macro field + the book); `tiles_of_chunk` (the face-edge walk only at a face edge); `applies` (the artifact's sea is not `DRY_M`); the tile walk generalised by tile size (`tiles_within_of`, the artifact's answer unchanged at 64); `fine_reach_m` (rung 12's ask ring, bounded by the ground the eye sees, one tile past it); the raw record (the cube corner's empty cells restored from the chart); `FINE_VERSION` and the input word. (2.2) the shard: `vd_sim::stub::fine_ship` (the seam `FineTiles`: tick, want, parts; the emitter after the artifact's, eight 32 KiB parts a tick a session, each tile once) and the store rows (families 9 raw and 10 finished, schema 41, parts of 32 KiB keyed by the input word); `vd_bins::fine_source::FineWork` (threads on `VD_SOLVE_CORES`, never more in flight than threads, the reasons interleaved by rank, a stored record read back and never solved again, a tile finished once its 3 × 3 block is raw, what no reason names leaves memory); armed in `vd-shard` beside the artifact ship (at boot from the store, and on the tick the solve lands). (2.3) the wire: `BulkMsg::FineTilePart` (disc 7), PROTO_MINOR 37, the floor 36; the gateway relays it undecoded and only to a session at 37. (2.4) the client: the receiver assembles the parts (at most 64), decodes, parks a tile before its head; `field_for` waits at rungs 0–12 on such a body until every fine tile of the chunk is here and reads through `FineField`; `field_at_rung` the same. (2.5) THE BAND: `with_fine_band_m` (the greater of the octaves' bound and the law's tan 35° × the node's half-diagonal, 4 055 m on the home planet) on the client's chunk lane, the shard's artifact source and the fine provider. OWED IN B2: the gateway's re-send of a fine part the link sheds (the artifact tiles have it); the client's acknowledgement (B81 Q3; going live, §4.3); the refusal naming the fine tiles a chunk waits on; the shard's own ground read through `FineField`; the far reach of an orbiting eye (thousands of tiles named — a bound by the solve's rate, F9's bounded ask, measured first); a face's edge (the one-chart cut) and a part tile; the unit tests of the new sim, gateway and client lines; the pins the band moves (re-recorded in the test pass).
- 2026-10-11 — B2's UNIT TESTS WRITTEN (the sim's fine part rows and fine ship, the gateway's minor gate, the client's fine arm, the wire's index list, the band's rule; NOT RUN — B74) and THE WHOLE WORKSPACE LINT-CLEAN with every target (`cargo clippy --workspace --all-targets -D warnings`; the bench example's style findings fixed, two structural ones allowed by a stated reason). THE PROVIDER HEADLESS ON THE BENCH (`erosion_bench --fine-work 3,23,69`: the shard's own `FineWork` over the stored home artifact, 7 workers = half of 14, a store in memory, the eye 2 m over the belt tile's centre): 323 tiles named at the stand; THE 3 × 3 RING UNDER THE EYE FINISHED AT 19.9 s; all 323 finished in ~200 s; the shard's tick cost by the provider 3.7 ms at worst (4 118 ticks); the raw fields left memory as their tiles finished; the store 215 MB in 6 864 rows; the stand's tile ships in 13 parts. THE RENDERER'S STAND-IN RULE (the login's, `vd_client::stand_in`) asks the next coarser column in a waiting chunk's place up to the top rung, so on never-solved ground rung 13 stands until the fine tiles land; OWED: a landed ladder moving onto never-solved ground (the solve ahead, B4).
- 2026-10-12 — B2 IN THE CLUSTER (release, slot 37, headless capture clients only; no window opened). THE SHARD SOLVES, STORES AND SHIPS: the home planet's shard armed its fine tiles from the store (7 workers), shipped the stand's own tile first, and the client held every named tile (306 at the interior stand). TWO DEFECTS FOUND AND CURED: (1) a stand 4 tiles from a face edge (PosX 15, 4) — its reach (508 km, ~8 tiles) crosses the edge, a tile whose 3 × 3 block leaves its face never finishes, and the rung-12 parents of the near chunks read those tiles, so NOTHING near the eye was drawn (304 of 342 tiles came): the one-chart cut across a face's edge is now the FIRST B2 item, and the look's stand is chosen at least 10 tiles from every face edge (NegZ 22, 135: relief 2 772 m, the star 26.8° up at boot, the fine ground 5 107 m over the radius, 1.1 km under the coarse field — a valley the 128 m solve cut); (2) BEFORE THE FIRST FINE TILE the rung's field was the plain coarse field, so a column's span read on it was kept as FINAL and never read again: 3 843 of 3 989 chunks empty and 1 480 hole columns where the fine ground stood 1.1 km lower — CURED: where the level applies and no fine tile has landed, a fine rung's field is not here yet (every reader stands on a coarser level as a provisional answer and reads again); after it 14 172 chunks at rungs 0–9, NO hole column. (A capture without `--pilot` frames the whole box scene from far out by design — the eye 3.7 × 10¹² m off — not a defect; recorded so no one chases it again.) THE DEV STATE now reports `fine_parts`, `fine_tiles`, `fine_held`; the shard logs each fine tile shipped.
- 2026-10-12 — THE OWNER'S FIRST WINDOW LOOK AT B2 (the interior stand NegZ 22, 135; flying ~4 km up): *"Not sure what flat surface here is. Also there was no hull"*. MEASURED: the 128 m ground of the stand's 3 × 3 tiles holds NO flat cell (no 128 m step under 1 %) and none at or under the sea — the flats are NOT the solved ground. CAUSE (`erosion_bench --why-wait`): the rung-11 chunks at the drawn ring's edge waited on rung-12 parents reading tiles 640–770 km out, past the shard's reach (508 km = the seen ring + one tile), so they never built; under the stand-in rule a coarse chunk stays (at its own height) until every finer chunk under its footprint has arrived, and the 8 km field stood ~1.1 km over the solved valley floors with only the solved ridges through it. CURE: `fine_reach_m` adds ONE CHUNK OF THE TOP RUNG (254 km at rung 12) — 762 km, 702 tiles named at the stand, every edge chunk's parents named. The hull: none was berthed at this stand (the old one stands ~1 000 km off at the earlier flight stand). Checked headless from 4 km up before the next look.
- 2026-10-12 — THE FLATS, MEASURED FURTHER (headless, 4 km over the stand): with the wider reach the aloft ring names 1 088 tiles; 958 arrived and the fill stopped — the rest stand at or past this face's edge (~1 000 km off) and cannot finish before the one-chart cut, so the ring is never whole and the coarse stand-ins (rungs 12–14) never sink; the flats stay in the picture. NOT YET PROVEN by a picture with the ring whole (the face edge blocks it). THE OWNER: "Discuss first" on the cure (the stand-in rule is the owner's "Own height" ruling of 2026-09-30) and on berthing a hull at the stand. Nothing changed after that; the cluster idle.
- 2026-10-12 — RULING B86 (the owner, after the plain answers on the flats, the client's own solve, a loading screen and the bandwidth: "Yes please, add those … no teleport … put player at the starting position immediately … show the loading screen over the gameplay"): THE FINAL GROUND FROM THE FIRST FRAME — the advance calculation (the whole body once per world version, after the occupants' and the arrival places' tiles; the unvisited planet's case open), far copies first, the send-ahead by the closing speed, the player's disk cache (keyed by the input word; the acknowledgement names disk tiles too), the loading screen OVER the running game at login only (no teleport, no special login path), the safety net = cure B (amends the own-height stand-in for the fine level). Bandwidth ESTIMATES only (login ~10–15 MB; a link of ~10 Mbit/s at least, 25 comfortable). THE ORDER: the face-edge cut → the safety net → the owner's look → far copies → send-ahead → loading screen → advance calculation → disk cache. The design's §9 carries the order.
- 2026-10-12 — B86 ITEMS (1) AND (2) WRITTEN, lint-clean on every touched crate (`cargo clippy -p vd-terrain -p vd-bins -p vd-client -p vd-client-render -p vd-devproto --all-targets -D warnings`); NOTHING RUN (B74 — the owner's word asked for the tests and the bench). (1) THE FACE-EDGE CUT (`vd_terrain::fine::finish`): every piece of the join is computed in ONE chart chosen by rule — a corner point in the chart of the lowest tile meeting there, an edge's midpoint and each half of its cut in the lower of its two tiles' chart (tiles ordered by face, column, row) — and turned cell by cell into each tile's own chart (`points::chart_of`, the inverse of `chart_cell`); a four-tile corner is joined columns first in its chosen chart (rows first where a tile's chart turns those columns into rows); A CUBE CORNER (three tiles) starts its cuts at the corner itself and joins the three by `stitch::Meet::Three` — the tile's weight the product of its sides' weights across its two cuts, each neighbour's its side's weight times its side against the other neighbour across the bisector of the tile's own quarter (the two neighbours' cut lies on the cube's third edge, which no chart of the tile holds); one cut alone gives the two-tile blend to the integer. The drawing is now per quarter (`stitch::draw`), the B85 drawing to the integer inside a face (a test against the old drawing kept as the reference). `block_keys` names any tile's nine on any face; the shard's provider finishes every tile (its old face-edge refusal gone). The unit tests on a small cube (six faces of 3 × 3 tiles): both sides of every side draw the same heights across every face's edge, every tile finishes, rasters that agree finish into their own ground, a block that does not fit finishes nothing. THE BENCH `erosion_bench --fine-edge auto` (the home planet's cube corner with the most land, its tiles on three faces finished by the generator's own `finish`, the step across the face's edge against a tile edge inside a face and a line inside a tile, the slope break at the cube corner, the map). A KNOWN LIMIT: a body whose face edge leaves a one-node part tile (edge ≡ 1 mod 8; not the home planet's 1 216) cannot join that tile's cuts (the band reaches past its midpoint) and it does not finish (the safety net stands there). (2) THE SAFETY NET (B86 item 7): a chunk whose fine tiles have not landed is built at once on the ROUGH GROUND (the field under the fine ground: `ArtifactCache::rough_view`, `FieldPick::Rough`), marked rough (`ChunkGeometry::rough`, also when a parent's mesh stood on it), its column's span read on the same ground (provisional, read again), and built again on the fine ground the moment every tile it and its parents read is here (`ChunkLane::upgradable` / `upgrade`; the rough chunk stays drawn until the fine one lands; the parent cache builds a rough parent again for a fine reader); the fine build lands with the arrival ramp from its coarser surface, unsunk (never a whole jump). So the 8 km lid never stands over arrived fine ground: no chunk waits on a fine tile, the ring lands, and the own-height stand-ins sink as before. The probe's state reads `rough_builds`, `rough_upgrades`, `rough_resident`.
- 2026-10-12 — THE OWNER'S LOOK AT B86 (1)+(2) ("Straight to the window", no test run): *"No hull, and I saw the flat land, it dissapeared when all chunks were loaded"*. MEASURED headless at the same stand (`--capture --pilot`, pictures at 4–120 s): all 702 fine tiles in the client at 35 s (from the shard's store; the face-edge tiles finished in the owner's session); 121 chunks built rough, 63 rebuilt fine, none rough at 80 s; the wanted set whole at 80 s (14 183 chunks; the client's builders are the long pole). So THE PERMANENT FLATS ARE CURED (the ring completes); the flat land the owner saw is THE LOGIN'S STREAM-IN — the own-height stand-ins (rungs 13+) stand over the deep valley until every finer chunk under them is built (at 22 s the walker stood UNDER the lid), then sink. Item 7's stand-in amendment ("only where nothing finer has arrived") is NOT built for the login's stream-in; the loading screen (item 5) is the planned cover. THE HULL: berthed 4 m over the stand's height 25 m ahead, it stood inside the slope (the stand faces uphill). The server keeps a walker at its born height (no ground following, D-TERRAIN-4), so a hull over a slope cannot be walked into: hull 13 re-berthed by `erosion_bench --stand-pose`'s new berth finder (the flattest 40 × 12 m footprint at 30/45/60 m on sixteen bearings: 30 m out, the ground spreading 9.8 m under it, the hull 0.5 m over its top) and ACCOUNT 1000 SPAWNS ABOARD (checked headless: location the ship, 9.7 m over the ground).
- 2026-10-12 — B86 ITEM (3) FAR COPIES FIRST BUILT, lint-clean on every touched crate; unit tests written, NOT RUN (B74). A finished tile now ships as a RANGE of its levels (`fine::tile::range_record`/`decode_range`, form 2 cut from the stored record, nothing coded again): the shard names each tile with the finest level its view reads — each level's reach the rung's own ask edge bounded by the seen ground, plus one chunk of that rung and one tile (`fine_reach_m` per rung) — and ships the levels from that one to the coarsest the session does not hold yet; nearer, only the finer levels follow (`FineRecord::sent` keeps the finest level per tile). The book holds each tile from its finest level (`HeldLevels`, `insert_from`); a chunk is whole when its tiles hold its rung's level (`holds_all(keys, rung)`), else it stands on the rough ground and is built again when the finer level lands. PROTO_MINOR 38 (the record's form; the variant's shape unchanged; the floor 36; fine parts relayed only at 38). MEASURED headless at the stand (`--capture --pilot`, no window; the cluster restarted on the new bins): all 702 tiles in the client at ~15 s (35 s before), 1 776 parts (~9 100 before), the records by first level 81 / 88 / 192 / 19 / 103 / 219 (levels 0–5); 38 chunks built rough, none left at 90 s; the wanted set whole at 90 s (the client's builders remain the long pole); the orange shape over the valley in the pictures is HULL 13 (its box in the client's state), not a lid. ITEM 2's LOGIN PART stays open (the own-height stand-ins at login, ~80–90 s); the loading screen (item 5) is to cover it.
- 2026-10-12 — THE OWNER IN THE WINDOW (aboard hull 14 after hull 13 warped off the planet on the `X` ladder; re-berthed, the cluster restarted): *"I see the flat land (that we agreed not to show at all), plus there is no loading screen shown till all chunks are loaded"*. B86 ITEM (5) THE LOADING SCREEN BUILT NOW (ahead of item 4; lint-clean, no test run): `Terrain::ground_ready` latches for the session the first frame the picture holds the eye's own realm and every body the eye descends has its wanted set landed, no stand-in drawn and nothing on the rough ground; until then `draw_loading` (egui, the background layer: the dev text and the pilot's panel stay over it) covers the running game — window and capture alike — with "Loading the ground", a bar and "N of M pieces of ground"; the game runs under it unchanged (no teleport, no login path of its own). MEASURED headless at the stand (the owner's window open beside it): the screen up at 15 and 40 s (5 965 of 14 183), gone at 72 s ("the ground in view is complete", 14 183 wanted), the picture after it the finished valley and hull 14 — no lid. So the login's flat land is never seen; the client's own chunk building (~70–90 s) is the screen's length and the next thing to measure.
- 2026-10-12 — RULING B87 BUILT (the owner: *"Detailed pieces for players in a hull or any other realm that sees the planet … based on the distance from the rung, not in which realm I'm. And it's true for ANY realm"*); lint-clean on every touched crate, `cargo check --workspace --all-targets` clean; the unit tests written are NOT RUN (B74) and the gateway's fine-cache tests are NOT WRITTEN yet. ONE RULE, ONE CALL: `vd_terrain::artifact::fine_needs` (and `fine_needs_of_head` for a host that holds only the head) names the tiles and the finest level each needs from the eye's distance alone, for every viewer in every realm; the reach is the ground distance under the rung's ask edge (`√(ask² − height²)`; none where the eye stands higher than the ask), so a far planet seen from orbit names nothing finer than its coarse levels. TWO DELIVERIES OF THE SAME RULE: (a) the realm's own occupants — the planet's shard names their tiles on the TRUE ground it holds and ships them as before; (b) a viewer in ANY other realm (a hull, a station, another body) — the gateway, which alone holds both sides (SL2's clarification), sends the realm one `ArtifactWant { view }` per view, the shard answers each tile one level a record to the realm's audience, the gateway keeps the records in its realm cache and serves each session by its own distance, coarse levels first, inside the beat's 1 MB budget, with the head's band as its bound (the lowest ground for the horizon, the highest for the height: a superset of the shard's names); a view lapses with the window's time to live, and a tile no view reads is let go on both sides; a new head clears the cache. THE CLIENT'S ACKNOWLEDGEMENT (B81 Q3): `ClientControlMsg::FineHeld` (index 9, up to 512 tiles a message) states the levels the book holds; after a shed send the gateway's re-drive sends again only what the client has not acknowledged (before it, the re-drive sent the whole set again). PROTO_MINOR 39 (the floor stays 36). MEASURED headless aboard hull 14 (`--capture --pilot`, account 1000 spawned aboard, 9.7 m over the ground, the cluster restarted on the new bins; pictures at 15–120 s): BEFORE (path (b) absent) the hull's pilot got no fine tile and the ground never completed (10 916 of 14 966 pieces at 120 s); WITH (b) but the head band's lowest ground at the shard and no acknowledgement, 2 115 tiles named and 11 176 records received (duplicates by the re-drive), still 13 923 of 14 966 at 120 s; NOW 702 tiles (the true ground), 6 128 parts, no duplicate; 85 chunks built rough, none left at 90 s; THE LOADING SCREEN GONE AT 81 s ("the ground in view is complete", 14 966 wanted); the picture after it the finished ground from the hull. OPEN: the macro tiles aboard the hull arrive slowly (21 at 30 s, 41 at 60 s: the 1 MB budget is shared with the fine records — to measure); the client's own chunk building (~70–90 s) stays the loading screen's length; B86 items (4) the send-ahead, (6) the advance calculation (the unvisited planet's case open) and (7) the disk cache are not built.
- 2026-10-12 — RULING B88 (the owner on B87's two deliveries: *"one way only - through gateway!"*; *"I can be in the hull that stands on the planet. I need all being drawn using exactly the same machinery, despite of which realm I currently belong"*) BUILT; lint-clean (`cargo clippy -p vd-connection-plane -p vd-sim -p vd-bins --all-targets -D warnings`), `cargo check --workspace --all-targets` clean; the changed unit tests NOT RUN (B74). ONE PATH: every tile a session draws (the artifact's tiles and the fine levels) comes from the gateway's cache for the realm by the one call. THE EYE from the picture's own two inputs, by one formula (`gateway::artifact::session_view`): the eye in the frame of the realm the player stands in, carried into each drawn realm by its composed row; in the player's own realm the eye is the avatar's position, which the gateway reads off the snapshot that realm sends the player's client (`SessionEye`: the avatar named at the attach and at a crossing, its position read once a beat off the next accepted frame that holds it, the body decoded at most once a frame and only then; `artifact::avatar_at`), and the view goes back to that realm alone; for every other realm the eye is the player's realm's centre (SL7 proxy, its error the realm's size, inside the fine reach's one-tile margin of 64 km). DELETED: the shard's direct ships to its own occupants (`ArtifactShipped`, `FineShipped`/`FineOccupant`, their loops), the occupant-only interest width in `TileSource::tiles_under`, and the gateway's record of tiles relayed to named sessions (`relayed_tiles`, the re-drive's `relayed`/`resend`, `tile_key_of`, `is_fine_part`, `artifact_tiles_resent`); the named-session relay itself stays for slice 9's rows. No wire change. Tests rewritten for one path (the shard: an occupant is shipped no tile of its own, its gateway's view is answered; the fine record's order, pace and let-go through two gateways' views; the gateway: the beat's one budget by two view tiles, an owed pass follows the pictures, the beat asks every active session for its eye, every new transfer forgets an owed pass).
- 2026-10-12 — B88 MEASURED headless (`--capture --pilot`, the cluster restarted cold on the new bins before each run, the clock from the client's first answer). THE FIRST ONE-PATH RUN (the walker at the stand, account 1001) FOUND THE GATEWAY'S ORDER WRONG: inside each realm's turn the fine levels went before the realm's head and pyramid, so for about 30 s the beat's megabyte went to them, the client built 16 pieces of ground in 30 s (`awaiting_artifact` 10 637), the far planets' heads waited 20 s, and the loading screen went at 83 s. CURED: every drawn realm's tiles and head and pyramid go before any realm's fine levels (`serve_artifacts`: the coarse pass, then the fine pass), and the shard answers the fine records at a BYTE pace (`FINE_BYTES_PER_TICK`, 256 KiB a tick, at least one part) instead of eight parts a tick. A LEVEL-BY-LEVEL order (every tile's coarsest level first) was TRIED and REFUTED: 2 157 rough builds, frames at 93 ms, 3 305 pieces drawn at 90 s — the near pieces the client builds first need the near tiles' finest levels first, so the nearest tile goes whole first, on both hosts. AFTER: the walker — all three planets' tiles at 10 s, all 702 fine tiles (3 064 parts) at 45 s, 795 rough builds, the ground whole at 60 s, THE LOADING SCREEN GONE AT 63 s (72 s on the old direct path); the pilot aboard hull 14 — tiles at 10 s (before: some after 30 s), the same 702 tiles in the same 3 064 parts as the walker 30 m away (one machinery), THE LOADING SCREEN GONE AT 70 s (81 s before). OPEN: the fine tiles now ride the gateway's per-player pace (one megabyte a beat, ~0.8 MB/s ≈ 6.4 Mbit/s, set against the transport's 4 MB retry buffer), below B86's 10 Mbit/s estimate — a pace set by the link's own drain is the cure to measure; the client's frames run 60–130 ms while it builds (T4's readings); the gateway's fine-serve order has no unit test yet.
- 2026-10-12 — RULING B89 (the speed step: "do all 5 … check performance, but not run full gates … judge visually in the window"). THE FIRST MEASUREMENT (headless, 1284 × 720, the hull stand after the load, `VD_GPU_CLOCK=passes`): 14 526 chunks, 48.1 M vertices, 2.64 GB of meshes, the GPU frame 36.3 ms — the main pass 15.6, the capture's probe pass 8.3 (headless only), the depth downsample 3.8, the shadows 2.5, the sky 1.8; the terrain's own CPU loops ~3.6 ms; the window draws 2560 × 1440 at 4× MSAA with HDR and bloom, and the accepted temporal path (scale 0.67) is off by default; Metal unrolls the engine's indirect draws into one draw per chunk. BUILT (lint-clean on the touched crates, the tests compiled, NOTHING RUN — B74/B89): (1) A CHUNK WITH NO TRIANGLE IS HELD, NOT DRAWN (`Drawn::entity` optional: no mesh asset, no entity; 4 655 of 17 036 built chunks at the hull). (2) NO RADIAL ATTRIBUTE: the three ground shaders read a vertex's radial as its place less the body's centre, which the realm's band table now carries beside its step with the spin axis (`BandTableWords::set_frame`; the snow's latitude reads the axis) — 44 → 32 bytes a vertex. (3) THE DRAW FOLLOWS THE NEARER GROUND: the descent judges its drawn columns near to far against walls raised only by columns wholly nearer (Downs, Möller & Séquin 2001, on the skyline's own walls and test; `occluded_columns`), from the lead eye AND the drawn eye, with a margin of 0.02 rad plus a metre's step at the column's distance; a hidden chunk stays built and held (the 2026-09-16 walk-gap cure stands) but is not drawn, and a chunk that casts for a finer one is always drawn — 418–850 hidden at the two stands. (4) ★ THE FINE GROUND'S RUNGS HAND OVER BY THEIR CURVE'S STEP (`AskBound::for_fine_ground`, `curve_step_m`): where the fine level applies, every rung under 7 draws the Catmull-Rom curve through the 128 m points with no octave under it (B81 Q1), so its handover step is bounded by the law (the repose slope × 1.5 for the curve's overshoot, its bend `6·slope/128 m`, a triangle's miss the smaller of `k·d²/2` and `slope·d/√2`) and the T7 floor holds it within the ladder's own tolerance — the 1, 2, 4 and 8 m rungs hand over at ~56 m, 225 m, 0.9 km and 3.6 km instead of 0.87–7 km; rungs 4 and up keep the tier rule (screen-space geometric error, as chunked LOD and Cesium choose levels). MEASURED (headless, the same stands, warm caches): THE HULL — 5 380 chunks (14 526), 17.4 M vertices (48.1 M), 0.75 GB (2.64 GB), the GPU frame 18.8 ms (36.3), the main pass 6.8 ms (15.6), the load 32 s (66 s); THE WALKER — 5 718 chunks (13 833), 18.8 M vertices (46.5 M), 0.82 GB (2.56 GB), the GPU frame 19.0 ms, the load 28 s; THE PICTURES THE SAME: at the hull no pixel past 7 of 255 levels (7 past 4, mean 0.19); on foot only the ruler ball's shadow line moved (the sun's own move between the runs). OPEN: the window's own cost (4× MSAA at 2560 × 1440, the scale, bloom) and one draw for many — both read in the window first; 2 306 of 6 866 built chunks still empty (the column spans carry the octave bounds even on the fine ground); the snow edge is decided per vertex (a per-pixel cure noted).
- 2026-10-12 — B89, THE WINDOW AND THE FREEZES. THE WINDOW READ (2560 × 1440 Retina, 4× MSAA, the GPU clock; cold start): the loading screen gone at 37 s (70 s before the step); the GPU frame 20.9 ms — the ground 8.7, THE SKY 7.8 (its per-pixel march at full size), the shadows 0.8 — so the frame waits for the next display beat (32 ms, ~31 fps): one draw for many is NOT the limit (the GPU is), and the render scale is the lever left. THE OWNER: *"I think now I see freezes from time to time (even in elevation calculation), but quality is the same"* (flying the hull at ~5.5 km/s over the belt). MEASURED so far: the "band released wholesale" warnings came as often under the old ladder (up to 829 at once against 316 now); the planet's shard ran 1.4 ms a tick on the mean and over its 20 ms budget once in 5–50 s (25–42 ms); the GPU clock reads without waiting (every reading delivered); A STALLED-FRAME INSTRUMENT built (`terrain::FrameNote`, a frame later than 50 ms logs the terrain's own work in the frame before it) and A SLOW-CORE-STEP INSTRUMENT (the client binary's network thread, a step over 50 ms): at a headless cold login the late frames come while pieces stream in, the terrain's own work in them 3–11 ms (so the time is outside the terrain systems), FEWER builders make them WORSE (3 workers: 213 late frames, 68 over 100 ms; 7 workers: 130, 12 — so the builders' CPU is not the cause), and NO slow core step; at rest after the load no late frame. NEXT: the owner's flight in the window with both instruments, at the accepted temporal path and scale 0.67. ★ AN INCIDENT: a headless throttle test (`vdctl move 1 0 0`) pushed hull 14 at its whole rating (9 × 10¹² m/s²) off the planet; HULL 15 berthed at the same place and facing (`vd-build-ship --seq 15`, the same rating); account 1000 checked aboard it at 9.7 m. A headless throttle on the test hull is the whole rating: never above ~1e-9 of it.
- 2026-10-12 — RULING B90 ("let's take the most optimized version please"), after four window sessions: the new detail rule with the reconstruction at 0.67 (session 3: 573 late frames in 4 min), with it off at full size (session 4: the owner saw the same level differences; 411 late frames in 3.5 min, median 65 ms, the worst 143), and on again (session 5, flying to 20 km/s at 66 km: 218 late frames in 2 min, the worst 124 ms; ONE slow core step). THE OWNER: the differences are the same with every setting, and at 20 km/s they are the LOADING LIMIT (chunks on the rough ground first, their edges against the finished ground) — cured by B86 item 4, not the ladder. BUILT: the reconstruction at 0.67 is the window's default (`measure::RenderMeasure::from_env_window`, `WINDOW_RENDER_SCALE`; `VD_TEMPORAL=0` for a run; the capture keeps `from_env`'s reference defaults); lint-clean, the release client built. B89's item "one draw for many" is NOT needed (the GPU was the limit, and with the scale it is under the beat). OPEN: the freezes (~2 frames a second 50–150 ms late, the terrain's own work ~5 ms in them, the network thread on time) — inside the drawing side; next a profiler (Instruments' Metal trace, no code change).
- 2026-10-12 (later) — THE FREEZES' CAUSE MEASURED. The window's trace failed: Instruments' "Game Performance" template keeps only the last 5 seconds ("Windowed"), and those came after the window closed — no client row at all. A HEADLESS COLD LOGIN REPRODUCES THE FREEZES (264 late frames in 56 s), so the CPU profiler of every process ran on it (`xctrace record --template 'Time Profiler' --all-processes --time-limit 60s`): INSIDE THE LATE FRAMES THE MACHINE IS FULL — 13.9 of 14 cores busy, the shards 10.1 of them; the client's frame threads get LESS time than in a normal frame (the main thread 0.02 against 0.05 cores, the render thread 0.04 against 0.09, the compute pool 0.19 against 0.44): THE FRAME WAITS FOR A CORE. THE SHARDS' WORK: TWO FAR PLANETS' FIRST SOLVES (Planet 17313999383825979787 and the desert world Planet 17782101822166660494, 7 threads each, B64's half of the cores) — they start at EVERY login (six times today) and NEVER LAND: the shard stops 1–4.5 min after the session (the home planet's own first solve took 2 245 s), so the next login starts them again. THE PROOF (the same headless login, 60 s): as it is 247 late frames (77 over 100 ms, the worst 196 ms); with the solving shards moved to the background band as they start (`taskpolicy -b -p`, no code change) 2 late frames (none over 100 ms, the worst 78 ms); the load 30 s in both. MEASURED for the cure: on macOS a thread's lowered class is NOT inherited (a child of a "utility" thread starts at "default" again), so every solve thread must lower itself, the generator's helpers included. OWED, the owner's word: (1) the solve threads in a lower class than the tick and the window (`libc` in the shard binary, today test-only); (2) the first solve that never lands (a realm keeps its running first solve until it lands — an SL7 amendment — or the solve resumes, or B86 item 6).
- 2026-10-12 (later still) — RULING B91 BUILT (the owner: decision 1 yes, decision 2 option (a) "but it should not hurt the future (c)"). (1) THE SOLVE THREADS LOWER THEMSELVES: `vd_bins::thread_class::lower_to_solve_class` (macOS "utility", Linux nice 10; `libc` moved from bins' test-only list to the shard program's dependencies), adopted by the first solve's thread and the fine tiles' threads as the generator's START STEP (`vd_terrain::par::adopt_start_step` — a thread-local step every helper of `per_range`/`map`/`sort_keys` runs first and hands to its own helpers; the generator still calls no system). (2) WORK IN HAND (`vd_sim::stub::WorkInHand`, written by the shard every tick from its solve): an empty realm withholds its Empty self-report while its first solve has not landed, so the reconciler's "live and not empty" arm keeps it and its parents — no new data, no wire arm, the occupancy bit untouched. (3) A DEAD SOLVE THREAD ENDS ITS SOLVE (the worker read "still running" for ever on a panicked thread; now "nothing", once, and the shard logs it). Tests written, NOT RUN (B74): the start step on helpers, a solve thread and its helpers at "utility" (macOS), a dead solve thread, work in hand withholding Empty and never beating the bit. Lint clean on the four crates; the Linux half of the class call NOT COMPILED here (no Linux target installed). MEASURED, the same headless 60 s login: 12 late frames (none over 100 ms, the worst 78 ms) against 247 (77, 196 ms) before; the load 30 s in both; the two solving shards ran 9 of 13 threads at low priority. The keep-alive watch runs (the two far planets' shards past the cooldown until their solves land).
- 2026-10-12 (night) — B91's KEEP-ALIVE MEASURED ON THE DESERT WORLD: after the headless login left (19:24 UTC), every shard stopped within a minute except the two far planets with a first solve in hand and their parent chain (the star system, the galaxy, the universe) — five shards; the solvers' stacks moved through every step of a pass (the lakes' budget, the sweep and deposit, the basins, the rebound, the routing) at about 2.5 cores each, 82 % of their samples on the fast cores (the "utility" class does not push a solve to the slow cores on a quiet machine). THE DESERT WORLD'S FIRST SOLVE LANDED at 22:25:48 UTC (10 943 s, 26.2–26.5 s a pass, ~414 passes; its store 5.7 → 334 MB) and its shard stopped one second later by the usual rule. Planet 17313999383825979787 runs on (~72 s a pass, its landing estimated ~03:30 UTC). OBSERVED: the desert world's artifact holds no sea (`sea_m=None`), so its fine tiles are not armed — the fine level applies only to a body with a sea today. A first solve's wall time on 7 lowered threads is bounded by the lakes' step on ONE thread (B73's registered one-core steps): each solver used ~2.5 of its 7 cores.
- 2026-10-13 — B91 EXPOSED A LATENT CRASH, CURED. Planet 17313999383825979787's first solve LANDED at 01:46:23 UTC (22 978 s, its store 5.7 → 667 MB) and its shard PANICKED the same tick in `Artifact::drawn_range_m` (B55's drawn range): "index out of bounds: the len is 6 but the index is 6". CAUSE: a body at the macro edge CEILING (2 048, a power of two) folds its pyramid down to ONE NODE PER FACE, and `node_at` reached at most two nodes outside a face — inside the partner face at every edge of two nodes or more, past the whole partner at edge one. MEASURED (`examples/pyramid_tops.rs`): FOUR home-system planets fold such a level — 17313999383825979787 (25 407 km), 17734272290252696003 (37 922 km), 6319532287849971384 (17 081 km), 14168809188858337943 (28 110 km); the home planet (top edge 19), the desert world (11) and the rest do not. Never seen before because their first solves never landed; it would have crashed each one at landing and at EVERY later boot, and the client too (its own drawn range on receipt; `level_for` reads the top level from far). CURE: `node_at` WALKS ON across the partner's far seam (one recursive call; no read changes at any edge of two nodes or more, so no stored world and no pin moves); a test (`a_one_node_face_walks_on_across_the_partner`: one out is the partner, two out either way is the opposite face), written, NOT RUN. MEASURED on the real stored world (`examples/stored_drawn_range.rs`): the digest the solve logged, the drawn range −9 914 .. 3 696 m, all 96 top-level stencil reads real; a headless login: its shard armed from the store, the desert world's too (no first solve at login any more), the client held both new worlds 2.3–2.7 s after their statements and drew on them, no panic; 2 late frames in 56 s, none over 100 ms.
- 2026-10-13 — THE TESTS RUN on the owner's word ("proceed with the changes"), the unit tests of the four changed crates in the debug build: the shard program's library 114/114 (the solve's class, the dead solve thread), the sim 678/678 (work in hand withholds Empty), the generator 350/350 (the helpers' start step, the one-node face's walk), the wire 107/107. TWO STALE TESTS from the fine-ground commits (written, never run — B74) FIXED, the code right in both: `a_gateways_views_are_answered_to_its_realm_cache_and_lapse_with_the_keep_alive` ran every beat at one tick (the rig's clock stands still unless a test moves it), so a beat's views never replaced the last's and never lapsed — each beat now has its own tick; `current_is_self_compatible_and_displays` still pinned the version string at v1.36 — now v1.39, the ledger's own test passing. The debug run took 44 min (the moon solves of the shard program's library, 42 min of it). The formatting owed since the speed step done workspace-wide (`cargo fmt --all`, nine files more, formatting only). NOT RUN: coverage, the process gates, the client's and the gateway's suites.
- 2026-10-13 — SEND-AHEAD'S FIRST STEP: THE MEASUREMENT (B86 item 4; the owner: "Please proceed"). INSTRUMENT: the fine work's meter (`vd_bins::fine_source::FineMeter`, logged by the shard as "fine work" beside each pace line: the reasons, the BACKLOG = named tiles with no finished record, raw solves and finishes with their mean time, records read back from the store, tiles sent); the client's stamp already carried `rough_builds` / `rough_upgrades` / `rough_resident`. A HEADLESS FAST FLIGHT of hull 15 from rest 5.1 km over the home planet (a push of ~408 m/s² measured, 0 → 20 km/s in 49 s, 30 s coasting, braked back to rest; the line rose to 1 117 km): (1) OVER STORED GROUND (the first ~29 s, up to ~11 km/s, under ~18 km) THE FINE TILES KEPT UP — the backlog 0–187, stored records read back at up to 318 per 5 s and sent at up to 1 121 tiles per 5 s, NO chunk built on the rough ground (1 090 → 1 092); but the client's refused requests WAITING FOR THE 8 km ARTIFACT'S TILES rose 1 569 → 10 925 between 3 and 11 km/s: the artifact tile ring does not lead the eye. (2) OVER UNSOLVED GROUND (from ~29 s) THE FINE TILES ARE SOLVE-BOUND: the backlog grew 71 → 20 690 tiles; a raw tile takes 6–16 s on one lowered thread (mean 6.0 s at first, 10–16 s later beside the client's own builders), so 7 threads made about one tile a second while the flight named 1 000–1 500 new tiles each 5 s; the chunks built on the rough ground rose 1 092 → 9 327 and their upgrades stopped at 3 031 (~57 s). (3) AT HEIGHT THE FINE REACH NAMES THOUSANDS OF TILES FOR THEIR COARSE COPIES ONLY (22 575 named at 1 000 km), each queued for a FULL solve. CONSEQUENCE: send-ahead alone cures only the artifact ring's lag and the stored fine tiles; unsolved ground needs the advance calculation (B86 item 6) or a faster tile solve, and a tile wanted only for its far copies should not queue a solve (the design's §4.1 rule for path B: served stored, never solved). Hull 15 rests 1 117 km over the home planet, still its child.
- 2026-10-13 (later) — SEND-AHEAD, STEP 1 (the owner: "Yes, please continue"). BUILT: A FAR COPY NEVER STARTS A SOLVE — the sim hands the provider each held tile WITH its finest level (`FineTiles::hold(&[(FineName, u8)])`), and the shard's provider starts a solve only for a tile some view reads WHOLE (level 0); a tile named for its coarse copies alone is read back when stored and otherwise left to the coarser ground; the meter's backlog counts the whole tiles only. MEASURED (a second low pass, from the berth to 12 km/s under 20 km, then up to 73 km): high up the shard named up to 3 304 tiles with the backlog 0 and no solve started (the first flight's comparable stretch queued 20 690). THE 8 km TILE RING IS NOT THE LIMIT (refuted the premise): it reaches 614 km around an eye 5 km up (9 tiles of 524 km), a minute's warning at 10 km/s; the client waited only briefly for a few tiles on other faces (another realm's, likely the moon's) near 9–11 km/s — so no lead was built for it. OVER STORED GROUND THE FINE TILES KEEP UP to 12 km/s low (no chunk on the rough ground under 20 km); THE CLIENT'S OWN BUILDERS ARE THE LIMIT there — 3 000–5 900 chunks wanted now and not yet built from 3.4 km/s on. A DELIVERY DEFECT FOUND, INTERMITTENT: the first login after the hull rested 249 882 km out (re-planted at its berth at the shard's boot) held 628 of the 702 tiles the shard named, read from its store and sent (2 176 records): 715 chunks stood on the rough ground, none upgraded, the loading screen never went; the next login from the same berth held all 702 in 46 s. Cause UNMEASURED (suspected: the gateway's fine cache and the shard's per-gateway record disagree after a view jumps or lapses for a beat, and neither resends). AN INCIDENT: a return pass computed its flight line from a near-zero vector (the hull was already back at its berth — the planet re-plants a hull at every boot) and pushed hull 15 to 249 km/s, 249 882 km out; braked to rest by measured velocity, still the planet's child, re-planted at its berth at the next boot. Tests: the sim's three fine-ship tests pass (the provider's trait changed).
- 2026-10-13 (later) — THE DELIVERY DEFECT FOUND AND CURED (the owner: "Proceed"). REPRODUCED on the first try (a headless login, the hull pushed out ~5 000 km and braked, logged out, the shards stopped, logged in again — the planet re-plants the hull at its berth at the shard's boot): the client held 622 of the 702 tiles, 715 pieces on the rough ground, none upgraded. THE MECHANISM, MEASURED by a gateway instrument: in one beat of that login no session's view of the home planet existed (the picture held no row of it for a beat), so no view went to the shard and the gateway's beat named no fine needs for it — and the gateway trimmed the realm's fine cache to the beat's (empty) needs, dropping all 471 cached records, while the shard, which got no new view, kept its record of them as answered and never sent them again. THE CURE (`gateway::artifact::trim_fine_cache`): the gateway trims a realm's fine cache only on a beat that named fine needs for it — the shard's own rule (its record changes only with a new view, or lapses with the keep-alive) mirrored exactly; a unit test (`a_realm_with_no_view_this_beat_keeps_its_fine_cache`). MEASURED after, the same jump twice: 702 of 702 held, the loading screen gone in 44 and 46 s, 652 rough pieces upgraded, none resident. OBSERVED BESIDE IT, NOT CHASED: the first login after a cluster restart took 122–150 s to its loading screen (a warm one 42–46 s).
- 2026-10-13 (later) — ONE 128 m TILE SOLVE PROFILED (`examples/fine_solve_profile.rs`: the raw tiles nearest the berth from the stored artifact, one thread, the default class; then the CPU profiler): 3.2–8.7 s a tile (mean 6.5 s), ~576 000 points a tile (the tile and its buffer, 10 × 10 nodes at 128 m). THE SPLIT: the stream law's rounds 81 % (the drainage TREE rebuilt every pass 54 %, the pass's own arithmetic with the fenced power 22 %), the domain (points + triangulation) 17.5 %, memory moves 8.5 %. THE PASSES: the coarse domain (rung 9, ~36 000 points) runs 10 rounds and the fine domain (rung 7) 3 rounds, each round until its node means settle or `MAX_PASSES` = 60 — and on every tile measured ALL THREE FINE ROUNDS ENDED AT 60 WITHOUT SETTLING (passes e.g. [60,60,60,60,60,17,18,22,8,60 | 60,60,60]), ~180 fine passes ≈ 70 % of the tile's time. So the fine ground's heights depend on the pass limit (an unconverged numerical result, B39's question at the fine level), and the solve's cost is mostly that unconverged tail. ESTIMATES (not measured): the whole home planet (~138 000 tiles) ~35 h on 7 threads today; a fine round that settled in ~10 passes would make a tile ~2.5× faster; byte-identical engineering (no allocation per pass) perhaps 1.2–1.5× more. A settle cure changes the fine tiles (FINE_VERSION, the stored tiles solved again); the engineering does not.
- 2026-10-13 (later) — WHY THE FINE ROUNDS DO NOT SETTLE, BENCHED (`examples/fine_settle_bench.rs`, a copy of the fine rounds with an instrument; nothing in the game changed; the owner: "let's optimize it"). NOT A CYCLE: after ~5 passes the bulk settles (the mean node moves 1.5–3 m), but ~4 000–6 000 of the 576 000 points change their receiver EVERY pass and only ~250 of them go back to the receiver of two passes before; 10–25 of the 144 nodes keep SINKING (one 718 m in 20 passes, others 4–10 m every pass) — the drainage keeps CAPTURING, and the round stops at 60 passes mid-drift. THE ROUNDS' OWN TARGET IS FAR FROM MET TODAY: each held node's fine mean against its row, max 1 260.7 m, mean 319.0 m (B84 accepted 1 233 m as 0.15 px at the switch). FOUR METHODS, the same tile from the same start (the fine part's time | the gap max / mean): the game today 6.4 s | 1 261 / 319 m; the uplift corrected every pass with the tree rebuilt (200 passes) 9.4 s | 287 / 53 m, still not settled; A FIXED NETWORK built once from the fine start (ruling B77's words), one exact pass and one uplift correction a round — 20 rounds 0.57 s | 742 / 179 m, 60 rounds 1.5 s | 540 / 116 m (the correction converges ~1 % a round where the 35° repose limit binds); the network rebuilt every 5 rounds, 120 rounds 3.4 s | 400 / 70 m. THE PICTURES (shaded relief of the tile, left to right: today, fixed 20, fixed 60, rebuilt every 5 at 120; outside the repo): the fixed network's valleys run PARALLEL in one diagonal direction (a comb — the start surface's slope, never reorganised), the kind of straight valleys B58/B76 refused; the rebuilt one is smoother and broader. So the fast fixed network is NOT taken on its numbers; the owner's look decides.
- 2026-10-13 (later) — B92 BUILT: THE 128 m LEVEL'S ROUNDS ON A FIXED DRAINAGE NETWORK (the owner on the bench's pictures: "I think they all look amazing, so take the most optimal one"). `vd_terrain::fine::l1::fixed_rounds`: the fine level's tree and flow are built ONCE from its start (ruling B77's "network built first"); each round is one exact pass of the joint law's steady state on it and the clamp-free half step of the rises; the slopes in logarithms (each point's ln(K·q) taken once with the network, one exponential a point a round); the rounds stop by the SETTLE LAW (no held node's mean moves over 5 m) within `FINE_ROUND_BOUND` = 180 (the old method's own pass budget for this level). The coarse start keeps its rebuilt rounds. MEASURED on the bench, three tiles beside the berth: settled at 75 / 57 / 60 rounds, the fine part 1.3–1.8 s, each held node's fine mean against its row max 509 / 837 / 403 m, mean 106 / 62 / 115 m (today's method on the first tile 1 261 / 319 m); the full step of the rises (n instead of n/2) settled at 67 rounds in 1.6 s — no speed gain, not taken. A tile 6.5 s → 3.2 s on one thread (the profile example). `FINE_VERSION` 2: every stored fine tile is solved again on its first want (the old rows stay in the store, unread). THE MIDDLE DISTANCE AT REST: after the change the berth's client held 43 of 702 tiles — a far copy never started a solve, so every far copy stood on the 8 km ground. NOW the provider serves every unfinished whole tile first and, when none waits, the nearest far copies, as many at once as it has threads (B81 Q4's idle work); one rule serves a tile and keeps its block's raw fields in memory — the first try kept them for the whole tiles only, so a far copy's fields were dropped at each tick and read back from the store ~1 300 times in 5 s with nothing made. MEASURED after (a headless login at the berth, 16 min, the owner's other work on the machine): the loading screen gone in 25 s, the client's fine tiles 23 → 191 at 5 min → 447 of 702 at 16 min (~13 tiles a 30 s); the shard solved 426 raw tiles and made 366 finished ones, read back 2 242 raw rows in all (2–20 per 5 s). OPEN, NOT MEASURED CLEANLY: a raw solve took 13–21 s on a lowered worker thread (37–49 s at the end, when the machine's load rose to 55–70 from other work), against 3.2 s for the same work alone on the bench — the share of the competition (the solve threads yield by B91) against the lowered class's choice of cores is owed a measurement on a quiet machine (`examples/fine_solve_profile.rs` now runs N threads, lowered or not).
- 2026-10-13 (later) — B92's FIXED NETWORK MAKES WALLS AND SPIRES (the owner's window look: vertical ribbed walls and a spire ~4 km from the berth, round hills with dark blotches at ~262 km, all on stored fine tiles). MEASURED (`examples/fine_settle_bench.rs census`: every link of the point graph read for its slope, walls across the drainage, pits and spikes; three tiles beside the berth, the same start): the rebuilt method (before B92) 0.0003–0.012 % of the links over 63°, 1–95 of them across the drainage, spikes ≤ 103 m, peaks 5.5–6.5 km; THE FIXED NETWORK 1.0–1.7 % over 63° and 0.24–0.37 % over 79°, 7 548–11 961 across the drainage, steepest drops 8.1–20.8 km, spikes ≤ 1 077 m, PEAKS 11.5–24.4 km. The cause: with the drainage never rebuilt, the two sides of a divide grow apart (no capture), and a point at the end of a long fixed path climbs 0.7 m a metre all the way; the node means stay near their rows (the fit read only the means), and the bench's top-down pictures hid the heights. REBUILT EVERY k ROUNDS (the settle law, bound 180): k = 1 settled on 1 of 3 tiles (124 rounds; 8.5 s where not), 0.0014–0.069 % over 63°; k = 2 SETTLED ON ALL THREE (78–132 rounds, the fine part 2.7–4.6 s), 0.022–0.047 % over 63°, 138–330 across, spikes ≤ 144 m, peaks 4.7–5.6 km, the fit max 349–417 m / mean 46–97 m; k = 5 and 10 keep 0.14–0.25 % over 63°. The owner's choice owed.
- 2026-10-13 (later) — B93 BUILT (the owner: "Let's try (1)"): the 128 m level's drainage is built again after every second round (`l1::REBUILD_ROUNDS` = 2, `l1::fine_rounds`, `FINE_VERSION` 3). MEASURED with the game's own rounds (the census on the same three tiles): settled at 132 / 78 / 78 rounds — the bench's numbers exactly: 0.0216 / 0.0238 / 0.0474 % of the links over 63°, 138 / 178 / 330 across the drainage, spikes ≤ 144 / 96 / 136 m, peaks 4 984 / 5 604 / 4 658 m; a whole tile 5.9 / 4.1 / 4.2 s on one thread (load 20 from other work). Next: the near tiles re-solved headless, then the owner's look at the same stand.
- 2026-10-13 (later) — THE BERTH STANDS ON THE GROUND (the owner in the window on B93's ground: "the hull berth under ground"; the plan "berth → measurement → choice", the owner: "Go!"). BUILT ruling B81 Q6 for parked children (`vd_sim::stub::stand`, `vd_bins::ground`; D-TERRAIN-11): the planet reads its live ground under each parked child — the fine tiles it holds, the 8 km ground elsewhere — and stands a buried or touching child on it, belly 1 m over the highest ground under its footprint, following later changes over 0.5 s, the stand folded into the centre it authors. MEASURED (headless at the berth): hull 15's old berth lay 276 m under the B93 fine ground; at boot it rose 1 101 m onto the 8 km ground, then the fine tile joined and it came down 820 m onto the fine ground (+280 m over the berth) — the 8 km ground and the fine ground differ by 820 m at that point; with the dev spawn re-stated at the hull's standing centre the pilot boarded 3 s after the hull landed, the eye 9 m over the drawn ground. Owed (D-TERRAIN-11): the first statement on the fine ground (B81 Q4's idle reasons), walkers, the durable login place.
- 2026-10-13 (later) — WHY THE LAND IS FLAT, MEASURED (step 2 of the owner's order; `examples/relief_scales.rs`, one rule for every source: the local relief = a window's highest less its lowest, land windows only, ~128 m cells; SRTM 1″ tiles averaged to ~128 m, outside the repo). THE HOME PLANET (741 finished B93 tiles around the berth, ~1 900 × 1 700 km): at 1 km p50 53 m (27.8 % under 20 m); at 5 km p50 120 m (29.6 % under 50 m); at 41 km over the 4 096 m means p50 225 m. EARTH: Kansas N39W098 1 / 5 / 41 km p50 17 / 45 / 96 m; northern France N48E001 13 / 48 / 129; central Germany N50E009 87 / 229 / 506; Tennessee N35W086 55 / 216 / 346; Oregon N43W124 193 / 424 / 462; the Colorado Plateau N36W113 68 / 351 / 1 126; Taiwan N23E120 138 / 628 / 2 274. TILE BY TILE: the land splits into PLAINS FLATTER THAN EARTH'S FLATTEST (dozens of tiles whose whole 65 km relief over the 4 096 m means is 18–60 m and whose 5 km median is 10–25 m, against Kansas's 96 m and 45 m) and BELTS (5 km median 0.8–1.5 km, whole tile 2–3.9 km), with abrupt edges between them (e.g. a 22 m tile beside a 1 161 m one) — the owner's "mountains on the sides, the rest flat". THE SIDE VIEWS (same camera, 2 km up, 8° down; outside the repo): the home plain shows no texture at all where Kansas rolls gently; the home hill country (5 km 156 m, 41 km 431 m — numbers near Tennessee's and Germany's) shows smooth waves and no valley network, where Earth's hills of that height branch into valleys; the berth's belt shows big smooth slopes. CAUSES: (1) THE PLAINS' FLATNESS IS THE 8 km WORLD'S — the fine level holds each node's mean to its row, so a row set flat stays flat under any fine solver; the 41 km relief of the flat tiles is of the size B60's first relief gives at that scale (131 m at 110 km with β 2.09 → ~47 m at 41 km), the link NOT MEASURED; (2) THE HILLS' FORM (no valley network at 1–5 km) is the fine level's — its cause NOT MEASURED (the dry world, B78, is one suspect). The owner's choice owed: correct the 8 km world first (generator 27), or adopt a proven method for the fine forms.
- 2026-10-13 (later) — A AND B MEASURED (the owner: "continue with A and B"). B — A PROVEN SOLVER: fastlem's own `TerrainGenerator` (the Salève model, `n` = 1, `m` = 0.5; `erosion_bench --lem-own`, bench only) inside the same node hold on a home hill region (5, 116, 1108): FLATTER than our law (a few channel lines on flat ground; the hold stuck 646 m off), so swapping the solver does not help; our law on the bench's OPEN region (every edge site an outlet) cuts a dense valley network on the same ground. A — THE FLAT PLAINS' CAUSE AT THE FINE LEVEL, MEASURED (`fine_settle_bench F,TX,TY 60 lower<D>|channels<D>`, the game's own rounds): a tile's only outlets are the 8 km rivers' exits on its rim, each at the LOWER NODE'S ROW (the node's mean); with every node's mean held to its row, no valley can cut below the mean, so a flat row set stays flat. Lowering the exits under their rows (plain tile (5, 19, 131) | hill tile (5, 14, 138), 1 km / 5 km medians): 0 m 10 / 19 | 104 / 225; 100 m 37 / 71 | 140 / 300; 300 m 107 / 218 | 215 / 433 (Kansas 17 / 45, Tennessee 55 / 216); the node fit stays within ~100 m. The 8 km rivers INSIDE the tile as channels (a bed under the rows along each link) raise the relief further (plain 36 / 67 at 0 m, 121 / 229 at 100 m) but DRAW THE LINKS AS STRAIGHT GROOVES — refused (B58, B76). THE SIDE VIEWS of every variant: one even texture of small ridges ~1 km apart, never Earth's valleys at several sizes — the 10–50 km valleys must come from the 8 km world's own rivers (its plains' 41 km relief 18–60 m against Kansas 96, France 129). The owner's choice owed.
- 2026-10-13 (later) — B94 STEP 1 MEASURED, AND IT POINTS AT STEP 2. HOW DEEP A RIVER LIES UNDER THE 8 km MEANS (`relief_scales` "EXIT DEPTH": 8 km cells of 64 × 64, each cell's receiver the lowest of its eight neighbours' means, its exit the lowest ground on the shared edge; the depth = the lower mean less the exit; by the 8 km slope class): Earth's PLAINS 0–8 m (Kansas p50 8 / 0 m, northern France 3 / 0 m), HILLS 13–83 m (Tennessee 13–28, Germany 28–63, Oregon 65–83; the mountain tiles read negative — the 8 km receivers miss the real rivers there, the reading is not valid in mountains); the HOME PLANET's B93 ground 5 / 11 / 25 / 37 m by slope class — Earth's range. So a lawful exit depth adds almost nothing on plains: Kansas's relief comes from its 8 km means falling 16–80 m from cell to cell, which the home plains' means do not. THE LAWS (a read-only research agent; the papers outside the repo): no published law gives the depth directly; a lawful chain is Whipple & Tucker 1999 eq. 22 (the channel relief inside a cell from `ks = S·A^θ` and Hack's law; θ = 1/2.2 from the joint law) → Pike & Wilson 1971 (the depth under the mean = the hypsometric integral × that relief) → checked by Montgomery & Brandon 2002 (inactive areas `Rz ≈ 5·E`, E in m/Myr) and Ahnert 1970; every rate- or slope-read law gives ~0 on a FLAT AND STILL 8 km plain, and Earth's old plains erode 5–20 m/Myr — the still 8 km plain is itself the likely defect. STEP 2'S CHEAP PROBE RUNNING: the macro copy with the rain belt renormalised (`solve_copy::RAIN_RENORMALISED`, `belts_bench phase2+rain`; the belt's area mean is `0.09 + 0.91·8/15` = 0.575 on any body) beside the control `phase2`.
- 2026-10-13 (later) — B94 STEP 2's CHEAP PROBE MEASURED: THE RAIN BELT RENORMALISED DOES NOT CURE THE FLAT LAND. `belts_bench phase2+rain` (the macro copy with `solve_copy::RAIN_RENORMALISED`, 8 cores, 42 min; the control is the game's own world, the same digest as the stored artifact `6f92ab73…`): the 25 km relief (`examples/macro_relief.rs`, each land node with its eight neighbours) — the whole land p50 114 → 100 m, under 20 m 6.0 → 3.6 %, under 50 m 16.3 → 22.1 %; within 1 000 km of the berth p50 141 → 140 m, under 20 m 14.0 → 13.3 %; the land's nodes −7 %; the old plains' height mean / median 216 / 120 m (Earth's 485 / 349); the inner relief by Montgomery & Brandon from each node's last-pass erosion at 50 % of the land 0 m — HALF THE LAND IS STILL (B78's second finding), and more rain on still land wears it lower, it does not dissect it. EARTH AT 25 km (`relief_scales` "3x3 8km"): Kansas p50 46 m (0 % under 20 m), northern France 40 m (21 %), Germany 175, Tennessee 236, Oregon 220 — so the home planet's 8 km world is NOT flatter than Earth's plains overall; it holds a flat tail (14 % near the berth) like northern France's. The flat look at the 1–5 km scale is the FINE level's (the home plain 1 / 5 km 10 / 19 m against France 13 / 48, Kansas 17 / 45). The owner's choice owed.
- 2026-10-13 (later) — A BENCHED (the owner: "Start A"): THE LAWFUL EXIT IS TOO WEAK ON THE PLAINS. `fine_settle_bench F,TX,TY 60 lawexits`: each river exit under its row by `D = HI·Rf` — Whipple & Tucker 1999 eq. 22 (`ks = S·A^θ` off the 8 km world, θ = 1/2.2, Hack's ka 6.69 / h 1.67, xc 320 m, L the link) and `HI = (1−p)/(2−p)` = 0.194 from the same law's profile (p = hθ). THE PLAIN TILE (5, 19, 131): its 8 km slopes 0.008–0.011 % (Kansas's regional slope ~0.1–0.2 %), its drainage areas 4–288 km²: Rf ≤ 6 m, D ≤ 1.1 m — the relief 1 / 5 km 10 / 20 m (today 10 / 19). THE HILL TILE (5, 14, 138): D median 33 m, most 74 m (Rf up to 383 m): 1 / 5 km 113 / 251 m (today 104 / 225, +9 / +12 %); the walls census unchanged in kind (0.0038 % over 63°). So a published law at the fine level gives the plains nothing — their 8 km slopes are 10–20 times flatter than Kansas's, because nothing has raised the old plains for up to 2.6 Gyr (half the land still, the macro probe's reading); Earth's old plains stay tilted and cut by the slow rise and fall of continents (dynamic topography, epeirogeny) — a law the 8 km world does not have. A is NOT built (FINE_VERSION unchanged); the owner's choice owed.
- 2026-10-13 (later) — AN EARTH-LIKE STAND SEARCHED (the owner: "Maybe worth to try to find another home world? … it would be easier to understand if we are doing right things or wrong" — "Yes, lets try the search"). `examples/earthlike_search.rs` (read-only; THE world, SL5; the ranking is tool policy): the 4 000 star systems nearest home (to 92.8 light-years, 255 s), 36 000 planets, 2 089 with a solid surface, air and water liquid at the surface; ranked by the land-shaping facts' distances from Earth (gravity, tilt, air, water, day; the surface temperature ranks nothing — the charter's thermostat holds every wet planet at 288 K; the plates' age ranks nothing — one system age for all). THE HOME PLANET: 1.00 g, tilt 55.1°, 1.01 bar, water 1.97 Earths, day 72.1 h (distance 3.13). THE SHORTLIST: #1 `Planet(2100228823443039590)` 80.0 ly, 5 718 km, 0.83 g, tilt 21.8°, 0.70 bar, water 1.32 Earths, day 14.4 h (1.41); #2 `Planet(16159392535163369003)` 39.6 ly, 6 503 km, 1.04 g, tilt 12.4°, 1.09 bar, water 2.13, day 37.5 h (1.78); #3 `Planet(18348864443750092586)` 41.2 ly, 6 195 km, 0.95 g, tilt 23.9°, 0.92 bar, water 1.78, day 8.1 h (1.83). OBSERVED, NOT CHASED: many wet planets' tilts cluster at 53.0–53.8° (the tilt's own draw; registered).
- 2026-10-13 (later) — THE FINE LEVEL IS RIGHT IN AMPLITUDE WHERE THE 8 km WORLD IS EARTH-LIKE (`examples/planet_stand.rs stands`: three stands chosen by one rule — the whole land tile, all 64 nodes inland, whose nodes' median 25 km relief reads nearest Kansas's 46 m, Germany's 175 m and 1 500 m — each tile solved by the game's `solve_l1`, read by `relief_scales`' rule and drawn by its camera). THE HOME PLANET: the plain (25 km 46 m) 1 / 5 km p50 28 / 63 m (Kansas 17 / 45); the hills (175 m) 94 / 219 m (Germany 87 / 229); the belt (1 500 m) 551 / 1 591 m (Taiwan 138 / 628). THE SIDE VIEWS: the plain rolls like Kansas; the hills hold Germany's heights but read as rows of small ridges, not branching valleys; the belt reads as eroded mountains. So the flat look near the berth is the 8 km world's flat patch there (25 km relief under 20 m), not the fine level's amplitude; the hills' FORM stays the fine level's open item. (A first stand rule, the single node nearest the target, picked mountain tiles around one flat node — refused.) Planet #3 `Planet(18348864443750092586)` (System 2685011025939078752, 6 175 km, 8 411 136 nodes) solving on 8 cores.
- 2026-10-13 (later) — PLANET #3 SOLVED AND STOOD ON (the owner: "Let's go to #3 first"). `planet_stand solve` (the game's own macro solve, 8 cores, 1 988 s): `Planet(18348864443750092586)`, 6 175 km, 8 411 136 nodes, the sea 3 567 m, land 24.6 % of the nodes. THE 8 km WORLD (25 km windows, land only): p10 / p50 / p90 53 / 204 / 991 m, under 20 / 50 / 100 m 5.6 / 9.3 / 23.2 % — against the home planet's p50 114 m, 6.0 / 16.3 / 44.4 %, and Earth's Kansas 46, northern France 40, Germany 175, Tennessee 236, Oregon 220 m: #3 holds about twice the home planet's relief and a third fewer flat patches. THE STANDS (the same rule as the home planet's; 1 km / 5 km p50): the plain (tile PosX 68, 3) 30 / 63 m (home 28 / 63, Kansas 17 / 45); the hills (PosX 67, 20) 90 / 203 m (home 94 / 219, Germany 87 / 229); the belt (NegZ 60, 39) 362 / 1 092 m with a flat floor in 16–25 % of its windows (home 551 / 1 591). THE SIDE VIEWS: THE SAME FORM ON BOTH BODIES — the plain a fine even ripple in rows, the hills rows of small parallel ridges about 1 km apart, the belt ridges with saw-tooth crests and straight parallel gullies; Earth's tiles of the same heights (Germany, Tennessee) show branching valleys of several sizes and smooth broad hills. So the body's facts change HOW MUCH relief the 8 km world gives, and they do not change the FORM; THE FORM IS THE FINE LEVEL'S (the 128 m law as the game embeds it: each node's mean held to its row, the outlets only at the 8 km rivers' exits), on any body. The B80 bench's open region (every rim site an outlet) cut a branching network on the same law — the embedding is the suspect, NOT MEASURED. The owner's choice owed.
- 2026-10-13 (later) — THE FORM BENCH ON #3's HILLS (the owner: "Ok, proceed"; `planet_stand forms`, bench only; the tile PosX 67, 20; the bench's copy of `solve_l1` gives the game's heights BIT FOR BIT). FIVE WAYS TO MAKE THE TILE — A today; B every rim point an outlet (the B80 bench's open region); C the rise read off the 8 km world by the same law (`U = K·Q·S^n`) and held, no node hold; D = B + C; E no coarse start — ALL LOOK THE SAME and read the same (1 / 5 km 82–112 / 193–228 m; the held nodes' fit 22–52 m mean). So THE EMBEDDING RULES ARE NOT THE CAUSE. THE NUMBERS beside seven Earth tiles (each 640 × 640 cells of ~128 m): the branching (Strahler's orders over channels draining 0.5 km²: highest order 6, Horton's bifurcation 5.2; Earth 6–7, 3.8–5.0), the drainage density (0.74 km/km²; Earth 0.76–0.94), the rows (0.08; Earth 0.05–0.18) and the hypsometric integral (2 / 5 km 0.46 / 0.43; Germany 0.47 / 0.45, Tennessee 0.51 / 0.52) ALL MATCH EARTH — today's ground DOES branch (the drainage maps from above), so the earlier "no branching valleys" was WRONG. ONE NUMBER DIFFERS: THE SMALL-SCALE SHARE (of the relief inside 5 km, the variance under ~640 m) 0.12–0.15 against Germany 0.045, Tennessee 0.046, Oregon 0.093 — three times Earth's hills. A DIAGNOSTIC (not a candidate): today's tile crept by linear diffusion (D·t = 10 000 and 40 000 m²) brings the share to 0.038 / 0.011 but the side view looks FLATTER, not like Germany — so the roughness is a part, not the whole. FROM ABOVE: today's ground is ONE EVEN FEATHERED TEXTURE everywhere (every slope cut by evenly spaced side valleys of one size, sharp crests, no valley floors); Earth's hills hold smooth uplands with valleys cut into them, valley walls, and wandering rivers. THE SUSPECT, NOT MEASURED: the 128 m level is the law's STEADY STATE at every point, which is even by construction; Earth's old hills are TRANSIENT (an old surface cut by valleys that grow headward, slopes that creep). The proven way is the same law run FORWARD IN TIME with the hillslope creep law (Braun & Willett 2013, the Fastscape method); a bench of it on this tile is the owner's choice.
- 2026-10-13 (later) — THE FORWARD METHOD AND THE SOIL SLOPE BENCHED ON #3's HILLS (the owner: "Please continue"; `planet_stand evolve` and `forms`, bench only; nothing in the game changes). (1) THE SAME JOINT LAW RUN FORWARD IN TIME (Braun & Willett 2013's implicit scheme on the point graph; the creep law `D·∇²z`, D 0.005 m²/yr, implicit) from a flat old surface at the lowest river exit: with today's rises node by node (mean 2.1 m/Myr) the ground rises in ONE DOME PER 8 km NODE with valleys running straight down its sides (with the creep, smooth domes) — the per-node rise is a device of the steady level's node hold, not a rise the ground ever had; with ONE EVEN RISE the surface stays a FLAT PLATEAU cut only from the tile's few river exits (after 109 Myr most of the tile is flat). So the forward method needs inputs the 8 km world does not give a tile (where and when the ground rose, where its rivers cut INSIDE the tile); NOT a cure as it stands. (2) THE DESIGN's S1 SOIL SLOPE (landforms design §2.0; Roering et al. 1999 / 2007, K_h 0.003 m²/yr, ρr/ρs 2, S_c the level's tan 35°): each point's slope the gentler of the stream law's and the soil law's — the small-scale share 0.143 → 0.102 (Earth's hills 0.045), the side view almost unchanged: at the joint law's rates the soil reaches only ~170 m from a divide, under 1.5 points of 128 m. THE 128 m FORM WORK STOPS HERE (the owner: "I don't want to go incircles"): the level gives Earth's amount of relief, Earth's branching and Earth's hypsometry; its texture is about twice to three times too rough at 250–650 m and even everywhere — REGISTERED as an open item. What the owner saw near the berth is the 8 km world's flat patch (25 km relief under 20 m), not the 128 m texture. The owner's choice owed.
- 2026-10-13 (later) — ★ THE OWNER'S LOOK ON HILLS: "Actually it looked very good! Hills as hills." The window on the home planet's day side, aboard hull 17 berthed at the whole land tile (NegY, 18, 4) — picked by one rule (`planet_stand sunlit`: the tile whose nodes' median 25 km relief reads nearest Germany's 175 m among the tiles where the star stands 25–60° up; the star 43.6° up, 120° off the hull's nose), its 128 m tiles solved by the planet before the login. So THE 128 m LEVEL MAKES HILLS THE EYE ACCEPTS where the 8 km world holds Earth-like relief; the registered roughness (the small-scale share) does not spoil the look. What the owner saw near the old berth ("mostly flat") is the 8 km world's flat patches (B94 step 2, generator 27). FOUND ON THE WAY: (1) the first hills berth (NegX, 7, 95) was on the NIGHT side — in this world no body spins (the picture gate's reading), so the night side stays dark: every window berth is picked on the day side; (2) a place nobody has visited shows the flat 8 km ground for minutes while its tiles solve (the owner flew to the day side and saw hills turn flat when stopped — 72 tiles waiting at ~7 per 30 s; with Unity and Xcode running a tile took 30–60 s instead of 5 s) — the advance calculation and send-ahead (B86) are its cure; (3) a parked hull follows its ground's TILES (rises 303–432 m onto the 8 km ground when the planet drops the tile under it) and (4) the first login after a cluster restart times out — both registered in DEFERRED D-TERRAIN-11.
- 2026-10-13 (later) — RULING B95 (the owner: "the quality should be amazing on all levels" → "Yes, let's proceed please"): the 128 m form accepted; THE 16 m LEVEL BUILT NOW (design step B3) ON ALL LAND A PLAYER WALKS ON (amends the design's §3.6); then the 2–4 m level. The build starts with two read-only maps (the bench's 16 m code; the game's fine-tile pipeline and its L1-only assumptions).
- 2026-10-13 (later) — B95 BUILD, STEP 1: THE 16 m SOLVE IN THE GENERATOR (`fine::l2::solve_l2`, under the float fence, lint-clean, NOT committed; no game path reads it yet) AND ITS BENCH (`planet_stand l2`, hull 17's hills, tile (NegY, 18, 4): 25 128 m tiles solved, the 3 × 3 middle finished as the shard does, four 16 m tiles under them). BUILT: the 128 m flow over 57 km rebuilt from the DRAWN 128 m ground (tree, water with the 8 km rivers' inflow); each node's RATE read back from the joint law over its links (`U = K·Q·S^n`, the median; B95: on all land, where the macro present rise is nought); the 128 m channels by the 16 m law's test (the area over the contour at the 128 m spacing — at the 16 m spacing half of all 128 m links were channels); the rim's exits and inflows from the 128 m links that cross it; the warm start; the steady form (Freeman's sharing, the creep of Roering 1999 at D 0.003 and S_c 1.25); the hold per 128 m cell by its RATE with the drainage built again every second round (B93's rule one level down; the design's hold by SLOPES on a fixed tree made needles and knife crests). FOUND AND CURED: THE SPHERE'S TRIANGULATION CANNOT HOLD 16 m POINTS — the in-circle test reads a fourth point's height off the plane of three, about 3.5 units of the 40-bit directions at 16 m (220 at 128 m), the size of their rounding, so the flips turned for 30 minutes; `delaunay::triangulate_on_face` triangulates on the cube face's plane (the normal word dropped, the words shifted 8 bits, exact 2-D predicates; every tile of a face sees the same points the same way). MEASURED (four tiles, the rate hold, channels at the 128 m spacing): 17–33 s a tile on one thread; the 1 / 5 km relief 161 / 320 m against today's 128 m curve 133 / 277 m; THE FORM IS NOT YET BELIEVABLE — 9.0 % of the 16 m links over 35°, 0.75 % over 63°, flat steps and short walls in the views (today's curve: none over 35°); the hold never settles (200 rounds); the four tiles' joins before any stitch 8 m at the median, 54 m at the 99th. With NO channels (a test): worse (joins 97 m at the 99th, 1.2 % over 63°). THE CAUSE AS MEASURED AND READ: the channels stand ON the drawn 128 m surface, which is each cell's MEAN, so no 16 m valley can cut below it — a channel cell is pressed flat and its neighbours climb to their means in a short distance (walls) — B94's structure one level down. The owner's choice owed: the lawful channel bed under the 128 m mean (Whipple & Tucker 1999 eq. 22 with Hack's law and the profile's HI, the chain researched for B94 step 1) is the recommended next bench.
- 2026-10-14 — B95 BUILD, STEP 1 CONTINUED: THE 16 m LEVEL AS TODAY'S GROUND PLUS THE LAW'S DETAIL (the owner: "Can you adjust the formula and law, so we don't break what we already have today?"; the bench `planet_stand l2`, hull 17's hills, four tiles joined by the game's own cut and blend). THE LAWFUL BED, BENCHED FIRST: Whipple & Tucker's eq. 22 needs a channel longer than its 320 m head, so at a 128 m cell it gives a negative depth; the steady creep hillslope (Roering et al. 2007) puts a bed under its cell's mean by the banks' mean height — 0.24–0.28 m at this place's rate, so the walls stayed (12 % → 9 % of links over 35°). THE ROOT, MEASURED: two laws at two levels — the 128 m ground is the river law alone, and the creep at the 128 m level's own rate wants far gentler ground, so any hold FIGHTS today's ground. THE ADJUSTMENT (built in `fine::l2`): the 16 m law (rivers and creep under the 128 m channels) is solved ALONE, no hold; the 16 m ground is TODAY'S DRAWN 128 m GROUND plus the law's detail finer than 128 m (the law's raster less its own 128 m version, made as today's curve is made from its samples: the box means over each 128 m cell read back by the same Catmull-Rom); and the steady form settles by B93's rule one level down (the drainage built again every second pass, stopped when no 128 m cell's mean moves 1 m, within 180 passes — it was stopping at its 60-pass limit with divides jumping, which left scarps and a needle). MEASURED: a tile 3.7 s on one thread; each 128 m cell's mean against today's off by 0.8 m at the median, 2.7 m at the 99th, 5.1 m at most; the added detail 2.2 m at the median, 25–29 m at most; 1.49 % of the 16 m links over 35°, 0.35 % over 45°, 0.0015 % over 63°, the steepest 67.7° (today's curve: none over 35°, the steepest 33°); the tile joins after the stitch 2.2 m at the median, 12.0 m at the 99th, 22.8 m at most. THE VIEWS: today's hills in the same places with small valleys and ridgelets on their slopes; no needle, no cliff. NOT committed; no game path reads it yet; the owner's look and word on the pipeline owed.
- 2026-10-14 (later) — B95 BUILD, STEP 2: THE 16 m LEVEL THROUGH THE ONE TILE MACHINERY, END TO END (the owner: "Go"; ruling B96; built, compile- and lint-clean on every target and feature set, NO test run yet (B74), NOT committed). ONE MACHINERY FOR BOTH LEVELS (B81 item 4): `fine::level` states what makes a level a level (its rung, a tile's span in nodes, how far its raw raster reaches past the tile, its mean levels; `LevelGeom` per body), and the record, the finish, the read and the needs serve each level by the same code — the 128 m tile 8 × 8 nodes serving rungs 7–12, the 16 m tile ONE node (512 × 512 cells, its raster 64 cells past it) serving rungs 4–6, rungs 0–3 reading its raster by the curve. THE SHARD: the fine work keys every tile by its level; a 16 m tile solves once the 3 × 3 finished 128 m tiles around it are held (its flow reads 3 nodes past it); its record's input word carries the level; the shard's own ground (a parked hull's stand) reads the 16 m book first, then the 128 m book, then the artifact. THE GATEWAY: the needs of every viewer per level by the same call (`fine_needs_of_head`), the 128 m first; the records ride the existing `FineTilePart` with its level byte (no new arm, no new data class: the level byte was always there). THE CLIENT: a second book; a chunk at rungs 0–6 whose 16 m tiles have not landed is COARSE — built on the 128 m ground (a view with the 16 m level off) and built again when they land, as a rough chunk is (B86 item 7); the login's loading screen waits only for the 128 m ground; a reader of a rung's field (the eye's ground, a vertex's coarser surface, a column's span) reads the finest level that holds the point, and a column's span stays provisional until its 16 m tiles land. FOUND ON THE WAY: a level's numbers refused a tile too small to finish, so the client refused the small tiles its tests ship — the check moved into the finish, where the band is used. OWED (DEFERRED D-TERRAIN-12): the tests run (the owner's word), the 16 m solve's own unit test, the 16 m tiles' acknowledgement (an SL6 ask), the frame cost; then THE FIRST LOOK ON FOOT at hull 17's hills (B95 item 4).
- 2026-10-14 (later) — THE FIRST LOOKS ON FOOT ON THE 16 m GROUND (B95 item 4; built, linted, committed with the pipeline;
NO test run yet, B74). FOUND AND CURED ON THE WAY (headless logins at hull 17): the shard's queue put the 16 m solves before
the outer 128 m ring, so the ring's stored tiles waited behind 19 s solves (now every 128 m tile first, then the 16 m ones);
a chunk on the rough ground was built again only when its 16 m tiles had landed too, so the login's loading screen waited
for the 16 m level (now it is built again on the 128 m ground first); a chunk on the 128 m view could take a parent on the
8 km ground as its morph target (now the parent's ground follows the reader's view); a reader of a rung's field fell to the
8 km ground where a 16 m tile was missing (now it reads the finest level that holds the point, and a column's span stays
provisional until its 16 m tiles land); every frame asked every waiting chunk again (now only when its realm's artifact
changed — DEFERRED D-TERRAIN-12). THE FIRST WINDOW FAILED (an overloaded machine, frames of 0.5–3 s, one of 57 s; the
gateway closed the session and every shard shut down). THE SECOND WINDOW at hull 17: the loading 2 min 27 s, 36 538 pieces
(9 982 the day before: the near rungs' reach by the 16 m law's slope, the owner's choice "keep it, look now"), the worst
frame after loading 136 ms; the owner: "It looks ok". THE VALLEY STAND (`planet_stand valley`): the mountain tile (NegY, 19,
65), 1 200 m relief over 25 km, the star 58° up; the floor 1 172 m over the sea with walls at least 518 m high on both sides;
the 16 m law cuts a channel 10–13 m deep into the floor (the spawn moved down by the measured height); hull 18 flew off in
warp by accident (adopted by the star system), hull 19 berthed broadside 40 m away on the channel's bank
(`examples/valley_hull.rs`); the loading 3 min 45 s, 34 232 pieces; the owner: "Looks ok". OWED: the hand-over step
measurement, the tests, the login race and the store's size (DEFERRED D-TERRAIN-12).
- 2026-10-14 (later) — THE TEST ROUND (the owner: "Agree with your recommendations": the tests, the 16 m solve's own
test, the old worktree removed, then the 2–4 m level in a new session in the main checkout). The unit tests of the six
crates the 16 m level changed, run in the main checkout: the gateway's 283 passed at once; seven failures were found and
cured — three in today's tests (the client's rung-7 chunk now holds the nine tiles it reads, and a rung's field reads the
16 m ground where its tile is held; the triangulation test reads the words over 2⁸ as the 16 m tile does; the new 16 m
solve test stands its node where four held 128 m tiles meet), ONE REAL DEFECT (the planar triangulation hung on a point
set whose sum is nearly nothing — a 16 m tile at a cube face's centre; cured, DEFERRED D-TERRAIN-12) and three older test
defects from the speed step and the parked hulls' stand (the band table's frame rows, an exact float, a row's cell and
offset read apart, a hull lying along its up). Not run: the bins crate's three tests that solve the moon's 8 km ground
crawl at the utility thread class (registered). NEXT: B5, the 2–4 m level, beginning with its cost and the near pieces'
measurement (`examples/fine_steps.rs`).
- 2026-10-14 (later) — B5 STEP 1, THE MEASUREMENT FIRST, FOUND THE 16 m LEVEL BROKEN ON STEEP GROUND (the owner: "proceed" on
the B5 plan; read only, nothing in the game changed; this worktree, slot 22, given the solved world of slot 52 by the
worktree script's copy). THE NEAR STEPS (`examples/fine_steps.rs` on the stored tiles): at hull 17's hills every hand-over
step at rungs 0–3 stands far under the client's bound for the 16 m ground (the largest 0.55 / 2.25 / 4.89 / 12.9 m against
1.76 / 6.71 / 15.9 / 31.8 m), so the near pieces' reach could shrink about three times; at hull 19's valley (the mountain
tile, `planet_stand valley` 3,19,65) the steps stand far OVER it (rung 4 → 5 the largest 1 338 m, the 99.9th 242 m).
WHERE (`examples/fine_detail.rs`, the 16 m ground less today's 128 m ground at each 16 m cell): 589 of the 621 stored 16 m
tiles around the valley stand over 100 m off today's ground somewhere (a tile's largest: median 477 m, largest 2 016 m;
one 16 m link 2 156 m high). THE BENCH'S OWN SOLVE AGREES (`planet_stand l2` 3,20,66, the game's `solve_l2`): 7.09 % of the
16 m links over 63°, the steepest 89.1°, the law's detail up to 997 m, the joins up to 531 m — needles and walls in the
views (today's 128 m curve there: none over 63°, the steepest 53.4°); hull 17's tile 3,18,4 gives B96's numbers exactly
(0.0015 % over 63°). THE MECHANISM, MEASURED (temporary readings, removed): the law solved alone sinks its free ground far
under today's on steep ground — the median −83 to −176 m, the 1st percentile −569 to −1 061 m on the mountain tile against
−9 to −13 m and −44 to −56 m on the hills — while its channel points stay pinned at today's ground less ~4 m; the channel
points stand 56–148 m over their free neighbours (0.0–0.2 m on the hills), and 60–65 % of the links over 63° run from a
channel point down to a free point. B96's form (the law's raster less its own 128 m version) holds only where the law
agrees with today's ground at 128 m. A SECOND DEFECT: since B96 removed the hold, a pass on an unchanged drainage repeats
the last exactly, so the steady form stops at pass 2 before its first rebuild (`passes [40, 2]` on every tile, both stands);
built again every pass it does not settle in 180 passes and the walls grow (10.2 % over 63°, 31 s a tile) — so the loop is
not the walls' cause. B5 waits: it would copy this form one level down. The owner's word on the cure owed (B93 item 3).
- 2026-10-14 (later) — THE 16 m CURE ROUND, ONE DAY (the owner: "Please go"; bench only, the game's `solve_l2` with temporary
switches, removed after; nothing committed). EARTH'S 1 m LIDAR (US Geological Survey 3DEP, public domain, outside the repo in
`~/voxeldust_earth/lidar1m/`; B79 Q1: a measuring stick, no constant from it), read at 16 m by the bench's own census: the
San Gabriel Mountains (x41y380, relief 1 231 m at 5 km — the mountain tile's own 1 226 m) 17.6 % of the links over 35°,
2.80 % over 45°, 0.069 % over 63°; the Oregon Coast Range (x41y480) 6.6 / 0.065 / 0 %. THE PARTS, ONE AT A TIME (the
mountain tile 3,20,66 and the hills tile 3,18,4): the rates read from links at the threshold too, and single-flow water —
no change; no creep — the free ground over today's by up to 140 m, the hills 35 % over 35°; no fixed channel points — the
walls go, 1.19 % over 63°, the law's ground 340–580 m under today's. THE CAUSE: the rate read back from today's ground is
the dry world's (8.6 × 10⁻⁶ m/yr on the mountain, 5.5 × 10⁻⁷ on the hills), and at that rate the creep at Oregon's D wants
hillslopes far gentler than the 128 m river-law ground; so the free ground sinks and the fixed channels stand. THE PROVEN
METHOD (B93 item 3; B80's law, the one the 128 m level runs) PASSES BOTH STANDS: the joint law's steady state on the 16 m
points' tree, single-flow water, the threshold tan 35°, the rim's exits and the sea as the only outlets, B96's form kept
(today's ground plus the law's detail finer than 128 m) — the mountain 18.4 / 1.61 / 0.046 % (the steepest 85.6°), each
128 m cell's mean off by 4.3 / 9.8 / 28.9 m (median / 99th / largest), the joins 6.0 / 16.2 / 30.8 m; the hills 5.47 /
0.096 / 0.0003 %, 3.3 / 7.7 / 10.5 m, 5.5 / 13.8 / 17.0 m; no needle, no wall in the views. CONVERGED (B39): 40 → 80
passes move the shares by under 0.2 points and the median detail not at all (6.2 m, 9.0 m). THE SAME FORM UNDER 1.25
FAILS (40 % and 34 % over 35°): 1.25 is the creep law's own limit, not the slope hillslopes stand at. Times NOT measured
(the machine's load 57: Spotlight indexing the new files, Docker's machine running). Pictures: `/tmp/vd-b5/pairs/`. The
owner's look and word owed: the law change amends B82 item 1 (1.25 at 16 m) and B96 item 1 (the creep, the channels).
- 2026-10-14 (later) — B97 BUILT (the owner on the cure's six pictures: "Yes, I accept the cure"; ruling B97; built, linted on
the three changed crates and all their targets, NO test run yet (B74), NOT committed). `fine::l2`: the 16 m law is the 128 m
level's own — single-flow water, tan 35°, the rim's exits and the sea the only outlets (the creep, Freeman's sharing, the
pinned channels and the bank-depth bed are gone), the half step from the second pass (rebuilt from full steps a divide's
two sides kept capturing each other: the mountain tile still moved 170 m at pass 180), the settle law (1 m) within the bound
(180); `L2_VERSION` 2 (only the 16 m tiles solve again); the client's near-piece bound reads tan 35° for both levels (the
16 m bound at rung 0 1.76 → 0.98 m). THE BENCH WITH THE BUILT CODE: the hills tile settles in 53–76 passes (4.76 / 0.024 /
0.000 % of the links over 35° / 45° / 63°, the steepest 51.3°); the mountain tile reaches the bound with its largest cell
move 5 m and falling (18.57 / 1.146 / 0.000 %, the steepest 58.4°; the joins after the stitch 21 m at most). THE GAME'S OWN
PATH (two headless logins in slot 22, the stores cloned from slot 52; no window): the planet solved again the 16 m tiles
around each stand — at hull 19's valley 253 of 621 named in 21 minutes: 16.50 / 1.208 / 0.0126 % of the stored 16 m links
over 35° / 45° / 63° (before: 7 % over 63°), a tile's largest detail 39.5 m at the median and 53.4 m at most (before: 477 /
2 016 m), no tile over 100 m off today's ground (before: 589); at hull 17's hills 204 of 575: 3.86 / 0.029 / 0.0000 % (45
links over 63°, all within 8 cells of a tile's rim). THE NEAR STEPS (`fine_steps` on the new tiles): at both stands every
hand-over from rung 0 to rung 4 stands under the new bound (the valley's 1 → 2 m largest 0.11 m against 0.98; its 16 → 32 m
29.6 m against 35.6 m; before 10.5 and 1 338 m); at rung 5 → 6 the valley's largest 91 m stands over the 71 m bound, as
today's 128 m ground there does (76 m) — registered. THE SPEED, NOT MEASURED CLEANLY: on the shard a 16 m tile took 9–41 s
(7 threads at the background class, the machine's load 20–57 with Spotlight indexing and Docker's machine running); on the
bench 4.5–6.5 s on the hills and 10–16 s on the mountain (four at once, the load ~50) against B96's 3.7 s. OWED: the speed on
a calm machine, the near-piece count (the headless client draws nothing), the tests, the owner's look in the window.
- 2026-10-14 (later) — ★ THE OWNER'S LOOK ON THE B97 GROUND: "It looks amazing!" (the window in slot 22 at hull 19's valley,
the walker on the new 16 m floor — 19.7 m under the old spawn, the new law cut the creek deeper — and hull 20 berthed 40 m
away by `valley_hull`; hull 19's berth row in the planet's store stands 198 250 km from the centre, registered). MEASURED in
the session: the loading screen went after ~80 s with 9 680 pieces wanted (the day before at the same valley: 34 232
pieces, 3 min 45 s — the near pieces reach less far under tan 35°, and many tiles were stored); a 16 m tile further out took
up to 107 s while the window ran (the solve threads below the window, B91). NEXT: the tests (the owner's word), the speed
on a calm machine, then B5.
- 2026-10-14 (later) — B97 COMMITTED (`c5b83b7`, the owner: "Please commit all, then do everything else"; no push) AND ITS TESTS
GREEN: the library and binary tests of the three changed crates in release — the generator 354 passed (the 16 m solve's own
test on the new law among them), the client 399, the bins crate 111 (its three tests that solve the moon's 8 km ground skipped
as before, registered). A first run without `--lib --bins` also started the bins crate's process-tier tests (load 179, two
orphaned node processes); it was stopped and the orphans ended — the unit round runs `--lib --bins`. The worktree's build
folder and the Earth data now carry Spotlight's never-index marker (the owner: "do everything else"). Docker's k3d cluster
`voxeldust` runs (up 32 h) and is left running: the speed reading is labelled with it.
- 2026-10-14 (later) — B97's SPEED, READ UNDER LOAD (no calm machine this evening: an iOS simulator, Docker's k3d cluster and a
research job ran; load 18–26): `planet_stand l2`, four 16 m tiles at once — hull 17's hills 3.8–5.2 s a tile (53–76 passes;
B96's form 4.0–4.5 s at 42 passes under a similar load), the mountain tile beside hull 19 8.6–12.9 s (180 passes, the bound) —
about two to three times B96's. A LEVER, NOT BUILT (measured first, the owner's word): the settle law reads the law's own
128 m cell means, yet the game draws only the law's detail finer than 128 m; a divide that flips moves a whole cell's mean
but barely its drawn detail, so a settle law on the drawn detail may end the mountain's passes far sooner.
- 2026-10-14 (later) — B5 RESEARCHED AND DESIGNED (the owner: "do everything else"; documents only, no game change):
`docs/investigation/2026-10-14/ground_2to4m_design.md`, revision 2. Two read-only research agents (outside the repo,
`/tmp/vd-b5/research/`): the published laws and methods at 1–5 m (smooth is lawful on soil; the sharp things are channel
beds and banks, rock ledges and talus; creep at today's rates would erase the finer channels; no published method shows a
lawful 1–5 m height field at eye height) and Earth's 1 m lidar between 2 m and 16 m (MEASURED: a detail of 0.71–1.22 m RMS
under the 16 m Catmull-Rom curve, 11–18 % of the 2 m slope variance, 65–73 % of it on hillslopes and ridges, channels
0.7–2.2 m deep, rock steps only on steep mountains; the mountains' threshold plateau at a median slope 0.67–0.78 — tan 35°
is 0.70; a 4 m level holds ~90 % of the height detail, ~70 % of its slope share). Two adversarial reviews of revision 1: A
(rules) no blocker, 9 major; B (code) ONE BLOCKER — the 16 m flow an L3 tile needs had no buildable definition — and the
cost ~10× low. Revision 2: ONE 16 m FLOW RECORD PER L2 TILE (built once after the L2 tile finishes, its rim water from the
128 m flow, the rate per 128 m cell, kept on the shard); THE HONEST PRICE — an L3 tile costs as an L2 tile (4.5–15 s calm,
9–41 s in a running game) and the code's reach names ~58 tiles for rung 2 alone, ~150 for rungs 2–3, so the 4 m ring at a
new place takes ~1–6 or ~3–15 minutes in a running game; the provisional ground against B86 item 1, the near pieces (~5×
the rung-0 pieces), the stored unit (quarter metres = a 3.6° slope step at 4 m), the wire (a minor gate; the
acknowledgement as a new appended arm, an SL6 ask), the terrace on the fine ground (it escapes the bound and the probe), and
every code change listed. The owner's five answers owed (Q1 the price, Q2 the provisional ground, Q3 the threshold at 4 m,
Q4 the terrace, Q5 the acknowledgement) before the bench.
- 2026-10-14 (later) — B97's SPEED ON A CALM MACHINE (the owner stopped Docker: "Docker is stopped, please proceed"; the load
5.6 at the start): `planet_stand l2`, four 16 m tiles at once — the mountain tile beside hull 19 8.8–13.3 s a tile (180
passes, the bound; ~84 ns a point a pass), hull 17's hills 3.9–5.4 s (53–76 passes) — the same as under the evening's load,
so the price is the solve's own (B96's form: ~4 s at 42 passes). THE LEVER REFUTED (a temporary reading, removed): the
drawn detail (a point's height less its 128 m cell's mean) moves as much as the cell means — at pass 180 on the mountain its
largest move is 5.2 m, its 99th percentile 0.89 m, ~40 000 points over a quarter metre; the hills at pass 50, just before
they settle, read the same (5.2 / 0.89 m, ~61 000). A settle law on the drawn detail would not end the mountain's passes
sooner. The mountain's tiles stop at the bound with the readings converged by N against 2N (40 / 80 / 180 passes).
- 2026-10-15 — B5's BENCH (the owner: "please continue with 1"; the bench took the design's recommendations for Q1, Q3 and
Q4; Q2 and Q5 stay open for the build; built, linted, NOT committed, no test run). CODE: the shared solve `fine::refine` —
the 16 m solve's set-up, steady form and B96 raster moved out of `fine::l2` unchanged (PROVEN BYTE FOR BYTE: eight 16 m
tiles' digests at hull 17 and hull 19 equal before and after, the "before" built from the commit in a temporary checkout
and its binary shown to hold no `refine` code); `fine::l3` — the 16 m flow record (one per 16 m tile: its domain under the
128 m flow, the tree and water on the finished 16 m ground, the rate per 128 m cell) and the 4 m solve (rung 2, tiles of
512 cells, 128-cell buffer, settle a quarter metre within 180), NO game path reads it; the bench `planet_stand l3` (the
128 m and 16 m tiles solved and finished as the shard does, the record, 2 × 2 4 m tiles joined by the game's cut, the
census beside Earth's 4 m lidar, the views, the unit, the terrace). MEASURED: THE MOUNTAIN beside hull 19 matches the San
Gabriel Mountains at 4 m (25.1 / 5.33 / 0.0026 % of the links over 35° / 45° / 63° at sixteenth metres, Earth 21.6 / 5.01 /
0.364 %; the detail under today's 16 m curve 1.18 m RMS, 99th 3.22 m, Earth's steep tile 1.22 / 4.19 m) and draws rough
rock and gullies; THE HILLS at hull 17 overshoot Oregon (15.8 / 1.38 / 0 % against 9.4 / 0.52 / 0.002 %, the detail 1.39 m
RMS against 0.71) and draw a fine comb of teeth along their crests — the "feather" the design named. THE CHANNEL-HEAD LAW
(A·S² ≥ 500 m², Tarolli et al. 2009; hillslope points held on the 16 m curve) REFUTED: the hills went too smooth (0.84 %
over 35°) with single walls to 27 m, the mountain grew needles (19.6 % over 63°, steps to 247 m) — B97's pinned-ground
walls again. THE UNIT: quarter against sixteenth metres draws the same picture (no contour bands); the readings move (45°:
6.20 → 5.33 % on the mountain). THE TERRACE on the near ground: barely visible (+0.4 points over 45°). THE COST (load 20–48):
a 4 m tile 8.6–14 s on the hills, 17–40 s on the mountain, every tile at the 180-pass bound; the 16 m flow record 1.6–3 s a
node. Pictures: `~/Downloads/voxeldust_4m_bench_2026-10-15/`. The owner's look and choice owed.
- 2026-10-15 (later) — RULING B98: the 4 m level WAITS (its code bench-only); THE GROUND'S COLOURS BY LAW NEXT (on B75's first
surface look — rock by the soil's critical slope, soil, snow over the summer's freezing line, the first three-colour paint
table, DEFERRED "THE FIRST SURFACE LOOK" with its eight interims); then the 4 m level tested again with colours. A
CORRECTION: the report of 2026-10-15 said every ground pixel has one plain colour (read from §3's table, written
2026-09-24); the code draws the first surface look since 2026-10-10 (`vd_client::surface`, the fade shader's paint) — §3's
row "8e biome and soil" is stale on that point.
- 2026-10-15 (later) — THE GENERATOR'S TESTS GREEN on the shared solve (the owner: "Yes to all"): `cargo test --release -p
vd-terrain --lib`, 354 passed, the 16 m solve's own test among them. `fine::l3` has no unit test yet (registered). The
colours step started: two read-only research reports (`/tmp/vd-b5/colours/`: the code survey written, the laws and data
running).
- 2026-10-15 (later) — THE COLOURS DESIGNED (ruling B98 item 2; documents only, no game change):
`docs/investigation/2026-10-15/ground_colours_design.md` revision 2. Two research reports (`/tmp/vd-b5/colours/`: the laws
and 656 measured spectra; the code map) and two adversarial reviews (rules: 2 blockers — the shares per pixel in the shader
are a port refused by F7 item 3 and the ground design's F1, and biome classes may not rest on today's climate by B36 item 1;
code: 2 blockers — the same port, and THE CLIENT'S SUMMER READS A DRY PLANET since B22, its snow line a dry planet's).
Revision 2: colour = Σ share × paint; the shares computed once in the generator at the vertex (the shader only blends); ONE
table from USGS splib07 (CC0); the work in three phases — C0 the colours that do not read the climate (rock by the bed the
surface cuts, scree, regolith, snow and ice, the star's light, rule M with its gates), C1 the corrected climate (generator
27, a world change), C2 plants and soils by climate and the far fold (SL6). Two defects registered: the client's dry summer,
and the rock law (`S_c` 1.25) that cannot show bare rock on ground under tan 35°. TODAY'S ROWS (`examples/cover_census.rs`,
the rain read at each class's middle): the land's rain median 375 mm, 38.4 % under 250 mm, 26.4 % at or over 650 mm. The
owner's seven answers owed.
- 2026-10-15 (later) — RULING B99: THE TERRAIN BASE FIRST (the shape + the contract the game builds on; the look after).
THE ORDER: (1) generator 27 — the rain and the seasonal winds (B78's registered defects, B36 item 1); (2) the 4 m level IN
THE BASE (amends B98: its comb cured by law without colours); (3) the one-volume design revised for today's ground (beside);
(4) the volume — the solid pass with substances by law, then the water fill; (5) the edit system and the frozen patch;
(6) standing, collision and delivery beside 4–5; (7) the base freezes. The colours design PARKED (its substance half moves to
step 4). The parked work committed on the owner's "Yes". NEXT: generator 27's design and bench.
- 2026-10-15 (later) — GENERATOR 27'S BENCH, FIRST READINGS (ruling B99 step 1; the design
`docs/investigation/2026-10-15/rain_seasons_design.md` revision 2, one adversarial review answered, §11 the readings): the
sun, a latitude–longitude climate grid (the cube's two-point flux MEASURED 12–16 % wrong), the seasonal moist energy
balance (Earth's global mean exact, its rain belt within a month of GPCP's), the winds (the cells bounded by the eddy
limit, calm at their edges; NCEP's direction met on 70–73 % of the sea), the vapour and the rain on the climate grid (the
8-case matrix: the residence law with the storms' diffusion everywhere best — correlation with GPCP over land 0.72 with
the law's own winds; the saturation law waits for the ice–albedo law). The home planet's land under 250 mm 14.3 % against
today's 37.7 %. Pictures `~/Downloads/voxeldust_rain_bench_2026-10-15/`. No world change; nothing the game reads.
- 2026-10-15 (later) — GENERATOR 27'S BENCH, SECOND ROUND (the owner: "Both ok" — the order kept, ExoPlaSim approved): the
ice–albedo law (Earth's equator–pole contrast 31 → 42 K, Earth ~45); the 8 km mountains' rain (the Andes' east face 2 354 mm
against GPCP's 1 978, Tibet 245 against 290; no monsoon yet: the Himalaya's south face 102 against 1 153); the home planet's
land median 450 mm/yr, 16 % under 250 mm (today 38 %); the saturation law still waits for the land's surface energy split.
ExoPlaSim installed outside the repo and running the home planet (it cannot reach the charter's 288 K at 0.75 of Earth's
sunlight with ≤ 1 bar of CO₂: ~282 K, a stated limit). The chain wired into the bench copy (`belts_bench phase2+seasons`,
S3, running). Design §11.1.
- 2026-10-15 (later) — GENERATOR 27'S BENCH, THE FIRST MACRO WORLD WITH THE CHAIN (the owner: "Let's look on it first and then
decide"; design §11.5): the land under 250 mm 37.7 % → 9.7 %, the rain wet on the belt's windward face in place of the
hollows, the belts lower (over 2 km 5.5 → 2.9 % of the land). THE SPEED without a law change (the seasons in waves, the same
bytes on any core count; the heated winds' band order; the mountains' loops solved exactly: the worst seasons 202–250 rounds
→ 6–17); the second world (today's chain) solving at 13–33 s a pass. Pictures `~/Downloads/voxeldust_rain_worlds_2026-10-15/`.
- 2026-10-15 (later) — B99 STEP 3: THE ONE-VOLUME DESIGN REVISED FOR TODAY'S GROUND (documents only, beside step 1):
`docs/investigation/2026-10-15/one_volume_revision.md` revision 2 (two adversarial reviews — the code evidence and the
rulings — 52 findings: 49 accepted, 3 partly, the ledger in its §7). Found in the code: the 128 m and 16 m solve has no
floor for a closed lake (every pit spills; a dry basin under the sea's level reads as sea). Proposed: the fine solve ends its
rivers at the 8 km water's own ends; a water map in the finished tile (SL6 ask); rivers at every level by one law; caves
solid on both hosts until a dig opens one; a built area stores its own ground, its water always the newest world's. Ten
owner questions (Q1–Q10), none blocking step 1.
- 2026-10-16 — GENERATOR 27'S BENCH, THE SECOND MACRO WORLD (today's chain: the evaporation cure and the heated winds; design
§11.5): the land's rain 423 mm/yr on the median, 2.2 % under 250 mm (today 37.7 %, the first world 9.7 %); the spread
narrow (279–591 mm, 10th–90th), no desert; the heights as the first world's (over 2 km 3.3 % against today's 5.5 %).
Pictures `~/Downloads/voxeldust_rain_worlds_2026-10-15/` (1 today, 2 the first world, 3 the second). The owner's look and
the decision on the desert laws owed.
- 2026-10-16 — RULING B100: generator 27's climate is today's chain (the second world's); the desert laws POSTPONED
(registered in DEFERRED); the game first — B99's order continues with generator 27 into the game's solve.
- 2026-10-16 (later) — GENERATOR 27's SPEED ROUND (bench only; design §11.5 items 5–9): Anderson's acceleration, the
seasons taken in turn and the heated winds' exact drag balance cut a climate call 27.7 → ~20 s and end the round-bound
calls; the climate every 8th pass makes a home-planet solve 64–98 min. FOUND: a flickering rain (the drag's two-speed jump,
CURED) and a climate with more than one state on one ground (OPEN: the every-8th-pass run settled ~470 mm, the every-pass
run returns to ~510). The owner's choice of the next step owed. Pictures `~/Downloads/voxeldust_rain_worlds_2026-10-15/4_*`.
- 2026-10-16 (later) — THE CLIMATE'S MANY STATES: CAUSE FOUND AND CURED (the owner: "Option 1"; design §11.5 item 10): the
latent heating fed back one call late never settled (held still, the climate settles in 11 calls); the heated winds now use
the GROSS MOIST STABILITY (Neelin & Held 1987; `h_T` by convective quasi-equilibrium, Emanuel 1994) — on fixed ground the
climate settles in 12 calls, the drag in 3 rounds; the land wetter (668 mm mean). The cadence test (every pass against every
8th) runs.
- 2026-10-16 (evening) — THE CADENCE PASSES THE GATE ON EVERY GLOBAL READING AND THE TRACKED PLATES (design §11.5 item 11): the
climate every 8th pass against every pass — land, plains, mountains, relief, heights by cause, drainage, rain and plates 5 and
13 within B47's tolerance; three untracked plates' old plains 11–15 % lower. A home-planet solve 63 min (7 cores, shared)
against 2 h 6 min; the lakes' budget now the largest part. Pictures `5_*` (every 8th) and `6_*` (every pass).
- 2026-10-16 (evening) — RULING B101: the moist-form world's look given ("Looks ok"); generator 27's climate = the moist form
every 8th pass; NEXT the chain into the game's solve (B99 step 1's close).
- 2026-10-16/17 — B99 STEP 1b–1c: GENERATOR 27 IN THE GAME'S SOLVE (rulings B100–B102; built, linted, NOT committed, no test
run). CODE: `solve::ClimateSource` — a body with air reads the seasons' chain (warm from call to call, spun up first) every
8th pass with the running sea every pass; an airless body keeps the temperature law; GENERATOR_VERSION 27,
ARTIFACT_KEY_GENERATION 28. TWO DEFECTS FOUND AND CURED (2026-10-17): (1) the worker (`artifact_worker::run_solve_on`)
computed the shipped rows' temperature, rain and dryness again by the OLD law after the solve ran with the chain — now
`solve::solve_full_shipped_on` hands back the solve's own last reading over the final ground (a wet body: the lakes' last
reading; a dry body: one more reading with no sea); (2) the worker gave a DRY body its sea's word (`i32::MIN`) as the datum,
so the lapse shipped 173 K on every node of every dry world with air (MEASURED on the desert world, a 350 K world). AN
INTERIM: the star-locked body with air (`Planet(17313999383825979787)`, the charter's locked flag) keeps the temperature
law (registered in DEFERRED; the design stated none stood in the world). MEASURED: the game's home world (digest
[0x6ac9_f81d_0b21_0db3, 0xd3b9_c08d_8919_5424], 2 520 s on 12 cores, the sea 3 666 m, the ocean 77.24 %) equals the bench's
every-8th-pass world the owner judged (B101) byte for byte in its heights, water, receivers, discharge and provinces; 0.6 %
of its rain rows differ (the bench read its rows from a cold start). The land's rain median 391 → 559 mm/yr, under 250 mm
37.7 → 0.0 %, the land over 1 km 13.2 → 10.7 %. The desert world's ground and digest do not move (a dry world's ground does
not read the climate); only its rows move with the cure. Pictures `~/Downloads/voxeldust_gen27_worlds_2026-10-17/`.
THE PINS RE-RECORDED by the one-core solve (`golden_z_record`, 11 766 s): the digest equals the 12-core solve's (the same
bytes on 1 and 12 cores, B64), the identity's measured word 0x3253_a7dc_533b_0994, the sea 3 666 m, the ocean 7 724; the
release pin gate NOT run (the owner's word, B74). THE FAR WORLDS: the water world `Planet(6548333207712198820)` 594 s
(its floor's heights move on 1.1 % of the nodes), the desert world 7 213 s (the year's mean 76.1 °C against its charter's
76.5 °C; before the cure −100 °C on every node). THE STORES: slot 22's home, water and desert stores hold the new worlds
(`planet_stand store-put`, read back after a reopening); the generator-26 stores kept as `realms/slot-22-gen26-backup`.
- 2026-10-17 — RULING B103: THE OWNER'S LOOK ON GENERATOR 27 in the window: "Looks ok" (slot 22; every far world of the home
system opened from its stored generator-27 world, the moon solved itself; the release binaries built from this change).
FOUND: the stand rule (`window_stand`, `solved::walkable_stand`) reads the 8 km rows only — its stand, 76 m over the sea on
the row, stood 240 m under the sea on the 16 m floor (the 8 km node holds the coast; dry land 2–4 km away); the walker
stood at the nearest dry, gentle place on the stored floor (`valley_hull … dry`, 4.4 km away, 305 m over the sea) with
hull 21 berthed 80 m away. The large dry world's temperature row reads its ceiling (428 K) on every node against its
charter's 456 K. Both registered in DEFERRED.
- 2026-10-17 — B99 STEP 2's FIRST BENCH: THE 4 m COMB AGAINST THE SOIL LAW (the owner: "Please proceed"; bench only, nothing
in the game reads it; generator 27's world `/tmp/vd-fast/home27.art`, the stands of 2026-10-15: the hills (3, 18, 4) and the
mountain (3, 20, 66), sixteenths). CODE: `fine::refine::SoilLaw` and `steady(…, soil)` — each 4 m point the gentler of the
river law's slope and the soil law's (Roering et al. 1999/2007's closed form, K_h Oregon's 0.003 m²/yr, ρr/ρs 2, S_c the
level's tan 35°; its area drained per unit of contour); with no soil law the 16 m level's steady pass is unchanged;
`planet_stand l3` with `VD_L3_SOIL=1`. MEASURED (river law alone → river and soil laws; Earth's 4 m): THE HILLS — 95 % of the
points on the soil law; the detail under today's 16 m curve 1.38 → 0.07 m RMS (Oregon 0.71); links over 35° / 45°
15.87 / 1.33 → 6.08 / 0.08 % (Oregon 9.38 / 0.52); the comb gone, the hills as today's 16 m ground. THE MOUNTAIN — 93 % on
the soil law; the detail 1.17 → 0.21 m RMS (San Gabriel 1.22); over 35° / 45° 24.93 / 5.31 → 21.19 / 2.24 % (San Gabriel
21.63 / 5.01; today's 16 m curve 20.33 / 1.83); the gullies shallow, the rough face gone. THE CAUSE OF BOTH: this planet's
rates (hills 0.55, mountain 8.6 mm/kyr) are ~100× under Oregon's and the San Gabriel's, so the soil carries the rock almost
everywhere; Earth's own hill texture (ridge and chute, tree throw) and rock (the soil production limit, joints, ledges)
need facts the world lacks (the design's later families). EVERY 4 m TILE STOPS AT THE 180-PASS BOUND in both runs
(registered). A tile 20–23 s with the soil law, 28–48 s without. Pictures `~/Downloads/voxeldust_4m_soil_2026-10-17/`
(each: today's 16 m ground, the river law alone, the river and soil laws). The owner's choice owed.
- 2026-10-17 — G-OUTLETS COUNTED FOR THE ONE-VOLUME REVISION's Q1 (`planet_stand lakes`): generator 27's home planet holds
155 CLOSED lakes (331 925 km², 0.29 % of the land) and 1 009 SPILLING lakes (715 115 km², 0.62 %; the largest 231 098 km²,
4 383 nodes); of the spilling, 77 cover ten nodes or more with water 100 m deep or more, and 151 more two to nine nodes at
that depth (generator 26: 132 closed, 1 517 spilling; W11 counted 2 spilling at generator 14). So the receiver-end form
(Q1 a) leaves two thirds of the lakes' area without a floor; Q1 (b) (each standing water's level read by the ground's
solid pass, amending B79 item 3) is the revision's own answer when they are many. The owner's choice owed.
- 2026-10-17 — RULING B104: THE 4 m LEVEL PARKED (its price against its lawful gain on this planet; amends B99 item 2); the
16 m ground stays the finest shape; THE WATER NEXT (B99 step 4) on the one-volume revision's answers.
- 2026-10-17 — RULING B105: the one-volume revision ruled (Q1 (b), Q2–Q10 as recommended); one local commit after the copy's
control; the game's parallel track opens in its own worktree (B99 steps 5–6 move there); this worktree: step 4, then the
weather. FOUND AND CURED ON THE WAY: the bench's copy of the solve (`solve_copy`) still read generator 26's climate through
one global switch and one global warm state — now it follows the game (`CopyClimate`: the chain on a body with air that is
not star-locked, every 8th pass, its warm state per solve, the shipped climate kept in `Solved`); `-seasons` takes it out.
THE TESTS (B105 item 3's check): the generator 367 + 5 cured of 372 (the five read the solve's own climate, a cut in whole
metres, the moon's tile with the most land now (NegX, 7, 2)); the bins crate 113 of 114 (the copy's control, rerun on the
cured copy); the terrain crate now about an hour and the bins crate over three hours (the seasons' chain in the moon
solves; registered).
- 2026-10-17 — B99 STEP 4, SLICE W0: G-PIT-RASTER READ (the one-volume revision §3.10; `examples/water_bench.rs pits`, bench
only, on a copy of slot 22's store): around the coast stand of B103's window (16.3° S), each water spread from its own
8 km nodes through the drawn points under its level (the sea at its level, each lake at its water word). THE 16 m GROUND,
±4 km at 16 m: 23.0 km² under a water's level, 22.3 km² reached; PITS 0.70 km² (3.1 % of the points under a level) in 48
pits, 7 of 100 points or more, the largest 0.20 km² with its floor 25 m under the sea. THE 128 m GROUND, ±20 km at 128 m:
779 km² under a level; pits 0.74 km² (0.09 %) in 15, the largest 0.26 km² at −14 m. By the revision's rule (§3.4, no
hanging pond) the fill leaves them dry; a groundwater law that fills them is deferred (B105 Q8). G-CAVE-SIZE moved to the
game track with the dig path (its brief). NEXT: slice W1 (the outlets of Q1 (b), B94 item 1's exits, the river carve and
the water map in a bench copy; G-DIVIDE, G-SEAM-WATER, G-FACE; side views).
- 2026-10-17 (late) — SLICE W1 STARTED (bench only; no game path reads it): `fine::l1::OutletRule::StandingWater` and
`standing_water_outlets` — each standing water spreads from its own 8 km nodes through the points whose smooth base stands
under its level (the sea from the ocean's nodes, each lake at its word), a dry end node's floor, the rim's river exits kept;
`solve_l1_with`; `planet_stand water1` (both rules, one first water map, readings, side views with still water). THE LAKES
FOR THE STANDS (`planet_stand lakes`): the largest spilling lake 231 098 km² stands 3 089 m UNDER the sea's level (63 m
deep), the largest closed lake 211 236 km² 88 m under it (2 m deep); deep lakes to 1 817 m. FOUND: (1) THE BASINS UNDER THE
SEA'S LEVEL HAVE NO LAWFUL BASE LEVEL in the 128 m rounds — a node under the sea's level takes the sea's zero rise
(`U0_SEA`) and no hold (the hold's ratio reads heights over the sea), so today every point there is an outlet and the
ground is the smooth 8 km surface, and under the new rule the basin's dry slopes fall flat onto its lake's floor (tile
3,97,21: every cell wet). The cure owed: B94's base level — a basin's ground rises over its own water's level or its dry
floor, not over the sea; a short design first. (2) The bench's renderer drew water by whole 128 m cells (a staircase
shore); the shore must follow the smooth ground's crossing of the level (the revision §3.4's column rule).
- 2026-10-18 — SLICE S1 BUILT: THE SEA ON THE GROUND'S OWN LATTICE, PLAIN (rulings B105 Q10, B106, B107;
`docs/investigation/2026-10-17/sea_look_design.md`; the shard and the client only, no world change, no pin moves). The
shard ships the coast mask again (`artifact_source`: `BulkMsg::ArtifactCoast` parts after the pyramid; W9/W16's data
class). The client builds the sea's sheet on each chunk's own ground triangles (`chunks::sea_sheet`, W18's rule): a vertex
holds the sea where its 8 km node's word is the sea or land and its ground stands under the level (within two steps the
coarser field decides); one water point per ground vertex, the one-step hold, the morph read at the ground's target; a
pocket's and a lake's node hold none; a chunk built before the mask is built again when it lands. The floor under deep
water goes to the END of the ground's list, counted (`SeaSheet::floor_cut`): the renderer leaves it out only under a drawn
sheet, the lane keeps it. FOUND AND CURED: the first build cut that floor inside the builder, so a chunk over the deep sea
held no triangle, the renderer gave it no entity (B89) and its sheet never spawned — the sea stood as a band along the
coast with chunk-square steps, and the stars showed through the bare sea beyond it; now such a chunk stands as an empty
parent of its sheet. MEASURED headless (`--capture --pilot`, slot 22, generator 27): from 3 km over the coast stand on
four bearings, from 100 m over the sea 8 km off the coast (B20's gate stand), and from 30, 300 and 3 000 km facing the
coast — the sea to the horizon, ONE coastline that follows the fine ground (no node squares, no teeth, no speckle on these
stands), from 100 m no hole under the land and no skirt walls, the sun's glint from orbit. THE FRAME at the 30 km stand
(unpaced, 5 858 pieces, the control test beside): 22.7 ms with the sea, 23.9 ms without it. NOT YET MEASURED: the climb
through the rung swaps (W16) — the owner's look; W18's benches (`sheet_poke`, `mask_at_pixel`) not restored. SEEN BESIDE
(registered): the loading screen stays over about 30 km (B86 item 6; `VD_LOADING_SCREEN=0` for pictures); under load one
missing row released the planet's ground; a login whose planet shard boots slowly is closed by the gateway's boot limit
(a second login works); a row of small regular hills about 1–2 km inland along the coast, seen from 30 km (the ground's
census). Unit tests for the sea code written and compiled, NOT RUN (B74); the lane's rebuild path has none (HR5, registered).
- 2026-10-18 — RULING B108: THE OWNER'S LOOK AT S1 GIVEN ("It looks good.", in the window 100 m over the sea off the coast
stand). THE LOGIN'S SCREEN OVER THE SEA: the window at that stand never left the loading screen (22 pieces on the rough
ground, the shard's fine work empty); a diagnostic ("THE SCREEN WAITS", every 600 frames) at the 30 km stand names the
cause — rung-9 pieces at their ring's outer edge (NegX, x 72–73, y 99–109) lack the 128 m tiles NegX/34–35/47–53 at the
mean level rung 9 reads, while the shard and the gateway name those tiles at a coarser level only (the reach rule
`fine_reach_m` against the client's ring). The copy's control test PASSED overnight (18 905 s; the bins crate 114 of 114).
- 2026-10-18 — THE LOGIN'S SCREEN CURED OVER THE SEA AND AT 30 km (B108's finding; the owner: "Proceed"). THREE CAUSES,
each measured with the screen's own diagnostic ("THE SCREEN WAITS", every 600 frames: the pieces on the rough ground, the
tiles each and its parents lack, wanted or a stand-in, the stand-in's cover facts) and `water_bench reach` / `rough`:
(1) THE FINE REACH ASKED BY THE TIER RULE ALONE — the client asks rung 9 out to 704 km (its handover pays the 8 km
field's 1 620 m step, ruling T7's floor), the shard named the 128 m tiles at rung 9's mean level only to 445 km. CURED in
one home: `vd_terrain::artifact::rung_ask_m` (the tier rule raised by the floor of the rung's step, at the band's edge and
slack; the macro ring reads it too), `handover_step_m` (the octaves the coarser rung drops plus the field's step) and
`pyramid_levels` (the lattice's own count); `fine_reach_m` takes the rung's step, `fine_needs` the body. The client's
switch and the shard's agree on every rung (`water_bench reach`: rung 9 704 km on both). (2) THE MACRO RING READ THE
EYE OVER THE 8 km FIELD, the client over its drawn fine ground (100 m over the sea: 522 m against 857 m, the client's
horizon 23 km the wider), and added only the stencil past the ring while a rung-9 piece there is 32 km wide: four
rung-9 pieces waited on the next 8 km tile, the ladder never landed, and 22 coarse stand-ins over them stayed. CURED:
`BodyDefinition::fine_law_m` (B83's law, 4 055 m on the home planet) — the shard's macro ring reads its horizon over the
field less the law, its fine reach the horizon over the field less it and the height over the field plus it; the macro
ring and the gateway's whole ring add one chunk of the tile rung along its diagonal (`ring_margin_m`). (3) THE FINE REACH
ADDED ONE CHUNK'S EDGE where a parent reaches one chunk's DIAGONAL past its child (30 km: rung-11 pieces waited on their
rung-12 parents' tiles). CURED: the diagonal. MEASURED after (headless, the screen on): 100 m over the sea the screen goes
at 82–90 s, at 30 km at 102 s, no piece rough; 300 km up it waits on the on-demand solves (registered, B86 item 6). The
terrain crate's two tile-ring tests take the new margin; tests NOT RUN (B74).
- 2026-10-18 — SLICE S2 BUILT: THE SEA'S LIGHT (ruling B109: the depth law, opaque; the wind computed by the shard at
load). THE WIND: the seasons' chain keeps the year's surface wind per climate cell (`SeasonState::last_wind`: the mean of
the 16 seasons' winds east and north and the mean of their speeds); `vd_terrain::sea_wind` runs the chain once on a
STORED world (the rows' ground, the ocean from their facies, the sea's level) and gives whole cm/s, 97 KB on the home
planet (16 200 cells); `blows` is the one rule for whether a world has one (air with a day, not star-locked, a sea). THE
SHARD: the solve worker computes it after a first solve, or alone for a world already stored (`start_wind`; the realm
stays up meanwhile, B91); the store keeps it under the artifact's digest (`built_store::sea_wind_key`, family 11); the
ship is armed only when it is settled, and the head announces `wind_parts` (PROTO_MINOR 40 and its floor: a field append),
the parts `BulkMsg::ArtifactWind` (disc 8) after the coast's; the gateway caches them like the coast's and a cache is
whole only with them; the client assembles them (`ArtifactCache::wind`, `wind_held`), and a sea piece built before them
is built again when they land. THE LIGHT (`ladder_fade.wgsl`, `WATER_SURFACE`): each water point carries its depth at its
place and its morph target, its floor's paint words and height, and the Cox–Munk slope variance from the wind's bilinear
reading (`ClimateGrid::reading`, the longitude wrapped); the vertex stage colours it by Maritorena, Morel & Gentili (1994)
over pure water's absorption (Pope & Fry 1997) and backscatter (Morel 1974) along the sun's ray bent by Snell's law (the
sun's direction rides the band table's last row, since the view's lights are the fragment stage's alone), passed up by
Austin's factor; the fragment stage sets GGX's roughness to √(√σ²); the material states water's F0 0.0204. MEASURED: the
chain on the stored home planet 216 s on 12 threads (812 s on the solve's share under load, once; 83 s for another
planet); the year's speed 2.9 m/s at the median, 8.3 at 95 %, 12.1 at most, 1.9 at the coast stand (σ² 0.013). PICTURES
(headless): from 3 km the deep sea dark navy, the sun's glint a broad path, the sky's reflection toward the horizon; from
100 m over 857 m of water the sea dark with the sky's sheen; from 3 000 km the glint a soft wide patch. Two faults on the
way, cured: the vertex stage cannot read the view's lights (a pipeline error), and the sun's query met the placement's
own; the deep floor's cut stays the extractor's step (under an opaque sheet the floor is never seen; its colour comes in
the sheet's own law). Tests written in part, NOT RUN (B74; registered).
- 2026-10-18 — RULING B110: THE OWNER'S LOOK AT S2 GIVEN in the window at 3 km over the coast stand ("Looks amazing"; the
sky's part waits for the clouds); one local commit of S1, the loading screen's cure and S2; S3 (the waves) next.
- 2026-10-18 — SLICE S3 BUILT: THE WAVES AS SURFACE DETAIL (rulings B107, B110; the build note
`docs/investigation/2026-10-18/sea_waves_design.md`). Ten octave bands from 0.5 m to 512 m, each ONE 1D profile (Jeschke et
al. 2018) of 32 wavenumbers with seeded phases, moved by the deep-water dispersion on the universe's own clock (the
snapshot's `universe_seconds`, ruling T3), built each frame by a small inverse FFT (`vd_client::waves`, 0.47 ms a frame a
sea realm); 48 fixed 3D directions a band (a Fibonacci set turned per band by the seed), read along `x · d` with the eye's
place taken modulo each period in f64 — no chart and no seam. The band table carries the block (the profiles' slopes, each
band's list of the directions its spread keeps under the eye's wind with their shares). Each water point carries the
wind as a vector (the planet's frame, m/s); the fragment stage sums the bands a pixel can show (Pierson–Moskowitz energy
by each place's wind, the TMA factor by its depth), and the glint keeps Cox & Munk's variance less what the drawn waves
show. MEASURED on the way: 16 directions drew a net of straight crossing crests in the sun's path (cured with 48); the
spread at every pixel cost +57 ms a frame (cured: the spread read once under the eye). PICTURES headless: from 30 m
facing the sun the glint breaks into short crests; from 100 m fine ripples; from 3 km the same sheen as S2. Interims and
owed tests registered; no test RUN (B74).

- 2026-10-18 — THE OWNER'S LOOK AT S3 in the window, 30 m over the sea off the coast stand: *"waves definitely not like on
the sea (waves are not big enough), more like on windless lake"* → RULING B111 (the wind first, by law; the waves' method
re-used from open source inside B106/B107). THE WIND'S CAUSE, MEASURED (`climate_bench chain-winds`: the game's chain from
cold on a stored world, each season's wind in its two parts — the cells' law and Gill's departures; the outside readings by
`/tmp/vd-waves-check/compare_winds.py`, ExoPlaSim's months put on the chain's seasons by the year's angle): ON EARTH'S
CHARTER the chain's sea wind matches NCEP R1's 10 m monthly winds (the year's mean of the seasons' speeds over the sea,
median 4.1 against 4.1 m/s; the trades −3.6 against −4.8 m/s at 0–20° S in the lagged northern summer); ON THE HOME
PLANET it is a third of ExoPlaSim's (median 2.0 against 6.0 m/s; 1.2–1.6 against 6.4–6.5 m/s at 20° S–20° N), and the mean
cell's lower branch about TEN TIMES too weak (v 0.3–0.5 against 3.4–6.8 m/s in the cross-equatorial season; the summer
cell's westerlies 2.7 against 8.0 m/s at 20–40° N); Gill's departures about half of ExoPlaSim's stationary eddies (rms
0.5–1.6 against 2.3–3.5 m/s). So the cells' closure holds at Earth's tilt and spin and fails at the home planet's 55° tilt
and a third of Earth's spin. NEXT: the closure's terms by row (transport, gross moist stability, mass flux, share) on the
bench, the right published law with a read-only research beside it, then the owner's word before the world moves.
- 2026-10-18 — THE WIND'S STEP 1 ON THE BENCH (B111; the study `docs/investigation/2026-10-18/sea_wind_and_waves_study.md`;
NOT in the game's solve — the chain's change moves the world, so it waits for the owner's word). The research found three
factors in the cells' mass flux `ψ = w·F/g_ms` on the home planet: the balance's diffusive transport across the equator
(≤ 2.0 PW against ExoPlaSim's 7.8–8.6), the gross moist stability (40–61 kJ/kg against 13–16; `h_T` read at the summer
pole) and Siler's share (0.4); with ExoPlaSim's own ψ the chain's wind law gives ExoPlaSim's sea winds (5.70 against 5.68
m/s). BUILT IN `seasons::wind` (Step 1): `h_T` over the convecting tropics' band, the equatorial deformation radius
`√(c/(2Ω·a))` with `c = N·D/π` (Gill 1980) from the body's lapse rate and the 0.1 bar tropopause (Robinson & Catling
2014) — Earth ~14°, the home planet ~24°; a column whose own air outdoes it convects through it (`g_ms ≥ 0.06·h`, the
same quasi-equilibrium read locally; without it ψ ran to 30 × 10¹¹ kg/s at 59° S); the storm belts' westerlies only under
an easterly cells' torque (as `seasons::gill`). MEASURED: Earth unchanged (the sea's median 4.1 m/s); the home planet's
g_ms at the equator 20–30 kJ/kg, the polar band 5.4 → 2.7 m/s (ExoPlaSim 3.1), the −12 m/s polar easterlies gone, but the
sea's median only 2.0 → 2.2 m/s — THE BALANCE'S TRANSPORT (Step 2) IS THE MAIN LEVER. Also cured in S3's shader the same
day (the open-source study): the energy 1.69× too large (β 5/4 at the peak) and a band's step at one footprint (the
pixel's own filter).
- 2026-10-18 — THE WIND'S STEP 2 RESEARCHED (B112), NOT BUILT: no published conceptual closure is proven for a seasonal
cross-equatorial cell at a high tilt and slow spin; the nearest family (the weak temperature gradient, two layers over the
equatorial band, Bretherton & Sobel 2002) MEASURED in a NumPy replica of the balance gives the home planet ExoPlaSim's
~9 PW but Earth 1.9× the atmosphere's transport and a 50 m aquaplanet 6.6× GFDL's — it fails two of three references in
every variant; the lever is the sea's surface exchange by the cells' own wind (MEASURED in ExoPlaSim: the calm summer sea
stores, the windy winter trades evaporate), with the land's exchange and the free troposphere's outgoing heat — a
two-layer intermediate climate (the study §5 items 5–6). Step 1 stays benched, uncommitted. The owner's word asked.
- 2026-10-18 — SLICE W1: THE BASE LEVEL BUILT ON THE BENCH (B113 item 3; B94 item 1; the one-volume revision §3.2; bench
only — `OutletRule::StandingWater`, the game's tiles unchanged): each macro node's BASE LEVEL is the first standing water
its 8 km receiver chain reaches (the sea at nought, a lake at its word) or a dry chain's end floor (Powell 1875: the sea the
grand base level, a lake a local one) — `fine::l1::base_level`, `base_levels`; the rounds hold a node whose row stands over
its base level, the half step reads `(row − b)/(mean − b)`, and a read node's first rise is the land's over its own base
(today all three read the sea, so a basin under the sea's level was the sea's floor). MEASURED on tile 3,97,21 (the basin
whose slopes fell flat on its lake, 17 October): today's rule ran 1 pass a round (nothing held), the base level 13–176
(the slopes held); 97 465 of 409 600 cells wet against 98 086. THE SIDE VIEWS (`/tmp/vd-w1-base/`, outside the repo):
today a smooth uneroded bowl round the lake; with the base level eroded ridges and valleys down to the lake. The bench's
water is still drawn by whole 128 m cells (the staircase shore, 17 October's item 2) — next.
- 2026-10-18 — THE WIND'S RESEARCH BESIDE (B113) HIT A BLOCKER (the study §5 item 7): today's cells' wind law gives the
tropical band's wind BACKWARDS on the home planet (strong over the summer half, calm over the winter half — ExoPlaSim and
NCEP the reverse), so the surface exchange by the cells' own wind cannot be lawful and the balance ↔ wind loop does not
settle; next piece the heating-driven wind law with a vapour model in the replica. THE PLANET'S WATER MAP drawn from above
(`climate_bench art-maps … <tag>_water.png`, the 8 km world: the sea, every lake, the rivers by discharge; outside the repo
`~/Downloads/voxeldust_lakes_2026-10-18/`): 1 164 lakes at the 8 km scale (155 closed, 1 009 spilling; 0.9 % of the land);
rivers to the sea with ≥ 100 / 1 000 / 10 000 m³/s: 360 / 24 / 0. Two possible defects seen, unmeasured: BRANCHING
LAKES filling whole valley systems in the basin under the sea's level (east of the belt), and straight lines inside the
large closed lake.
- 2026-10-18 — SLICE W1: THE RIVER CARVE ON THE BENCH (B114; the one-volume revision §3.5; bench only —
`OutletRule::StandingWater`): `fine::carve` — each link of the level's own settled drainage takes Leopold & Maddock's
width and mean depth from its discharge (the row's class rule, the body's gravity factor, `river::channel_width_mm`); a
channel WIDER THAN THE CELL is carved across its width in a parabolic section of the law's area (the greatest depth 1.5 ×
the mean) and its water stands at its bank (the steady state's height along the link; `L1Tile::river`); a narrower river
is the cell's SHARE (its width over the cell's; `L1Tile::river_share`), a tint. `planet_stand rivers` lists the largest
mouths (5 066, 4 053, 2 533 … m³/s by the rows' classes) and their tiles; `water1` draws each tile from above. MEASURED on
tile 5,74,80 (the largest mouth): 811 cells of carved river (the trunk ~280 m wide, two to three cells), the narrower
rivers a faint tint at their share. Picture `~/Downloads/voxeldust_lakes_2026-10-18/river_tile_5-74-80_from_above.png`.
OPEN: the 16 m level's carve (from ~17 m³/s), the water map (W2), the unit question of the width table's year (the
table's test reads the Julian year; the chain sums the rain over the body's own year — about 5 % in a width).
- 2026-10-18 — SLICE W2, STEP T1: THE RASTER'S WATER MAP IN THE TERRAIN CRATE (B114; the one-volume revision §3.4;
bench rule only): `fine::water::raster_water` — the identity from each raster cell's 8 km node (the sea at nought, a
lake at its word), the wet test from the raster's own ground, CONNECTION by a four-neighbour spread of each water from its
own nodes' cells under its level (no hanging pond), the higher level at a contact, a carved river's bank in its channel;
integers in quarter metres, one answer on every host. `L1Tile::water` under `OutletRule::StandingWater`. MEASURED: equal
to the bench's own flood cell for cell on tiles 5,74,80 and 3,97,21 (0 cells differ). NEXT (T2–T4): the raw record's water
plane, the finish's water (each finished cell takes the level of the raster its height came from, wet where the finished
ground stands under it), the mean levels' wet share and mean top, the tile record's form.
- 2026-10-18 — SLICE W2, STEPS T2–T4 IN THE TERRAIN CRATE (B114; bench rule only, nothing in the game's path yet):
THE FINISH CARRIES THE WATER — `stitch::draw_pick` (each finished cell the plane value of the raster that DOMINATES its
height's blend, `Quarter::pick`: the side of each cut it stands on, a missing side giving way, at a cube corner the
greatest weight) and `finish::finished_square_planes`; `tile::finish_water` (the level and share picked, wet only where
the FINISHED ground stands under the level) and `water_mean_levels` (a coarser cell's share the mean, its level the
highest full child). THE RECORDS: `WATER_TILE_FORM` 3 / `WATER_RANGE_FORM` 4 / `WATER_RAW_FORM` 2 (each level three
length-prefixed codes: heights, level, share; a dry cell's level coded as the one before it). THE BOOK HOLDS THE WATER
(`HeldLevels::water`, `insert_water_from`, `FineBook::water` — the nearest sample, never a blend). THE 16 m LEVEL
(`l2::solve_l2_with`): its settled drainage's channels carved in the law's raster BEFORE B96's detail (`refine::
raster_carved`: a channel narrower than 128 m arrives as detail, its bank moved by the cell's own offset), its identity the
128 m water whole at each 16 m cell, the connection searched again on the 16 m ground. THE BENCH `planet_stand water2`
(25 tiles at 128 m in 13 s, four at 16 m in 10 s, on tile 5,74,80): the finished 128 m tile — the sea's arms, the carved
trunk, the narrower rivers as tints along the valleys; the four 16 m tiles — the small rivers as thin tints, none over the
16 m carve's 17 m³/s in that square. Pictures `~/Downloads/voxeldust_lakes_2026-10-18/finished_128m_tile_…`,
`four_16m_tiles_…`. Tests written for the water map and the water record (not run, B74). NEXT: the game's path — the
shard's fine source (solve, keep, finish, store, ship the water records), the gateway's relay, the client's book and its
water sheet for lakes and rivers on the ground's lattice, the world move (FINE_VERSION 4, L2_VERSION 3, with the climate's
Step 1 as the next generator) on the owner's word.
- 2026-10-18 — SLICE W2 BUILT INTO THE GAME'S PATH (B114; lint-clean, NOTHING RUN — no test, no cluster, no window):
THE SHARD (`vd_bins::fine_source`, `GAME_RULE` = `OutletRule::StandingWater`): each raw tile solved with its water (the base
level, the outlets, the carve, the water map) and kept as three fields (`RawTile`: heights, level, share; `WATER_RAW_FORM`),
each finished tile by `finish_water` (`WATER_TILE_FORM`), the book holding the water (the 16 m level's identity reads it),
the levels shipped as `WATER_RANGE_FORM` (the gateway's relay reads its label: `range_label` takes both forms). THE CLIENT
(`artifact_book`): the water range decoded, held with its water. THE SHEET (`chunks::sea_sheet`): each vertex's water from
the fine water map at its place where the fine level serves the rung and its tile is held (the sea, a lake at its own
level, a carved river at its bank; a hollow no path joins stays dry — the S1 interim cured there), else the 8 km coast
mask's sea as before; a dry vertex beside the water takes its wet triangles' highest level; the floor cut by each vertex's
own level. THE NARROWER RIVERS: their share in the surface word's two spare bytes (own and morph target), the ground's
colour mixed toward deep water's own colour by it (`ladder_fade.wgsl`). THE WORLD MOVE: FINE_VERSION 4, L2_VERSION 3
(every fine tile solved again on its next visit). Interims and owed gates registered (DEFERRED, slice W2's own entry).
- 2026-10-18 (later) — THE OWNER'S LOOK AT W2 in the window over the basin lake (tile 3,97,21, 400 m up): *"The rest looks
good"* and *"The shores squared"*. THE CAUSE (read): the game's water read took the NEAREST sample's level, held only where
that sample's cell lay wholly under water, so every shore stepped along the raster's cells (128 m squares from afar, 16 m
near) — the design's column rule (§3.4) was in the bench's renderer and missed in the game's reader. CURED: the drawing reads
`FineBook::shore_water` (the highest full level of the four samples around the place, the share from the nearest; the sheet
wets each vertex where its own ground stands under it); the 16 m solve keeps `FineBook::water` (the nearest sample, its
identity), so no stored tile changes and no version moves. In the window again (the owner asked to proceed with the plan);
the owner's look owed.
- 2026-10-18 (later) — SLICE W1 ITEM 4: THE RIVERS LEAVE AT THEIR BED (ruling B94 item 1; bench A's law of 13 October):
`fine::l1::exits_at_bed` and `bed_depth_m` — each 8 km river that leaves a tile leaves under the lower row by
`D = HI·Rf` (Whipple & Tucker 1999 eq. 22 with Hack's law, `HI = (1−p)/(2−p)` = 0.194; the channel head at 10⁵ m², 316 m),
never under the node's base level (Powell 1875; where the lower row stands under the water the river runs into, it leaves at
that water's level). Example (the unit test, written, not run): 300 km² over an 8 km link, a 40 m drop: 57.1 m; a 1 m drop:
1.4 m. FINE_VERSION 5. Bench A's readings stand for its effect (plains +0–1 m; hills D median 33 m, the 1 / 5 km relief
+9 / +12 %); the side views beside Earth's (B94 item 1) owed with the owner's look.
- 2026-10-18 (later) — SLICE W1 ITEM 5: THE WATER MAP'S READINGS (`planet_stand water-gates F,TX,TY`: the 5 × 5 tiles solved
under the game's rule, the ring's nine finished with their water and stitched; the one-volume revision §3.10). ★ A DEFECT
FOUND IN FINE_VERSION 4 AND CURED: in the closed basin east of the belt (tiles 3,96 … 98,20 … 22) 433 252 finished cells stood
at exactly 0 m — a 2 km cliff at the lake. The probe (`planet_stand l1-probe`) found the chain: `standing_water_outlets`
kept a river exit only over the sea's level, as if the sea took every exit under it; no sea stands in a closed basin, so a
node whose 8 km river left the domain at −3 026 m lost its only outlet, its points filled to their spill at −2 314 m, the
rounds cut its rise by 0.0016 a round to nought, its logarithm ran to minus infinity and every height downstream became a
NaN, stored as 0 m. CURED: every river exit stays an outlet at any height; a dry end with no point under its row keeps its
lowest point; a domain no outlet reaches drains at its lowest point; the half step keeps a rise at the smallest positive
normal number (the floor the steady pass already gives the flow). After: 58 cells at 0 m (plausible ground). A SECOND DEFECT
OF THE FIRST CURE, CURED: an exit into the sea kept at the sea floor's row (−94 m) cut dry ground under the sea's level
(23 464 dry cells under it on the river mouth's square against 494); every exit now stands at least at its base level
(500 after). THE READINGS (river mouth 5,74,80 | basin lake 3,97,21): G-DIVIDE on the ring's raw rasters 0 | 0 (its control,
today's outlets' ground, 0 | 0 — not a failing control here); ON ALL 25 TILES 0 | 53 136 cells — a perched lake at −341 m
spreads into the −2 002 m lake (its 128 m rim cut under its level; the design's §3.4 item 6, DEFERRED slice W2 item 8);
G-FACE in the raw rasters 0 | 0 (the control, the connection switched off: 1 925 | 4 308), on the finished squares 27 |
1 058, every one within 64 cells of a cut (the finish's pick between rasters that disagree on the water; the basin's are the
perched lake's), steps over 1 m 0 | 456 (−2 002 against −341 m); G-SEAM-WATER across the cuts 0 | 1; dry cells under the
sea's level 500 (8.2 km²) | 1.82 million (the closed basin's dry floor). THE SIDE VIEWS (`/tmp/vd-w1-gates/`, outside the
repo; 1.5 km from the water, 150 m up): the coast and the river mouth meet the sea with no step (the flat delta's shore
jagged at the 128 m cell where the ground stands within a quarter metre of the sea); the plain's lake; the basin lake with a
smooth shore under eroded slopes; a dry pocket's floor. Not yet in the cluster (FINE_VERSION 5 re-solves every fine tile).
- 2026-10-18 (later) — FINE_VERSION 5 IN THE CLUSTER (the owner: "Deploy now"): the shard and the window client rebuilt
(the basin's cure, the rivers' exits at their bed, the shore's column rule), the tiles around the basin lake solved again
by a headless warm-up (about 4 minutes), the owner's window opened at the lake; the owner's look owed. THE SPILL LAW'S SHORT
DESIGN (the owner: "Short design next"; `docs/investigation/2026-10-18/lake_spill_design.md`): `planet_stand spill-count`
on 40 of the 1 009 spilling lakes (the 128 m tile of each lake's brim; the lowest 128 m path from the lake's cells to ground
of a lower node) — 10 of 40 spill under their 8 km level, the drop 4.0 / 28.8 / 502 / 773 m (p10 / p50 / p90 / most), none
drains whole in the tile (a lower bound: the brim's tile only; the closed lakes not counted). The design recommends ONE FINE
LEVEL PER LAKE in the shard (W11's own law on the 128 m ground; no new data crosses), the far step registered, and three
questions to the owner. SLICE W2 ITEM 8 WRITTEN (lint-clean, not yet in the window): beyond the fine levels a lake node's
vertex takes its lake's level from the rung's own field (the row's water word on the 8 km tiles, the pyramid level's highest
lake far), wet where its ground stands under it — before, no lake was drawn from rung 13 up.
- 2026-10-18 (later) — RULING B115 AND THE FULL SPILL COUNT (`planet_stand spill-full`, every lake over all its tiles' own
squares joined; 1 854 tiles in 857 s on 12 threads): 261 of 1 000 spilling lakes and 5 of 151 closed lakes spill under their
8 km level on the 128 m ground; the spilling lakes' drop 0.5 / 14.2 / 502 / 1 214 m (p10 / p50 / p90 / most), 6 drain whole;
74 lakes drop over 100 m, 29 over 500 m — mostly high mountain lakes of the belts whose 128 m spill lies near their 8 km floor.
The basin lake the owner looked at (−2 002 m) spills at −2 721 m into a dry pocket through a rim node's 128 m valley, the
same by its own raster (`fine::spill::raster_passes`, the shard's rule, written) and on the joined map (`spill-lake`). The
consequence for form (a): the smooth former floor between the two levels stands dry up to 1.7 km high on those lakes; the
side views decide (a′) (B115 item 1). `fine::spill` written (lake ids, the raster's passes, the fine level; a unit test,
not run).
- 2026-10-18 (later) — B115's CONDITION FOR (a′) MET, AND (a′) BENCHED (`planet_stand spill-lake`): the basin lake's pair from
one eye 4 km off, 300 m up — at −2 002 m a broad lake among eroded mountains; at its fine level −2 721 m on today's ground
the former floor stands dry as a broad smooth uneroded bowl (THE RING; pictures in `~/Downloads/voxeldust_lakes_2026-10-18/`
`basin_lake_at_8km_level_-2002m.png`, `basin_lake_at_128m_spill_-2721m_the_ring.png`). FORM (a′) on the bench:
`fine::l1::Waters` (each node's standing water: the sea, a lake at its fine level where named, none on a lake node whose row
stands at or over it) read by the outlets, the base levels and the water map; `solve_l1_levels` (the levels by lake id, the
lowest node of the lake); `L1Tile::spills` (each lake's pass in the raster). The basin lake's 18 tiles solved again at
−2 721.25 m: their spills give −2 721.25 m — THE LEVEL HOLDS AFTER ONE ROUND; 242 137 cells under water; the side view shows
eroded slopes down to the water and no ring (`basin_lake_form_a_prime_resolved_-2721m.png`). Mountain lake #688 (4 nodes at
3 005 m) drains whole at the fine level (its rasters' lowest pass 1 749 m, under its whole floor): a valley at 128 m, the
8 km lake only in the far map (B115 item 2's registered step). A defect of the bench on the way: it named a lake by its
middle node, not its lowest, so the first round applied no level.
- 2026-10-18 (later) — B115 FORM (a′) BUILT INTO THE GAME'S PATH (lint-clean, NOTHING RUN in the game yet; the design
§4): each lake's fine level by its own rounds in the planet's shard (`vd_bins::fine_source`: `Job::Round`, a lake's tiles
solved with that lake alone at the trial level, the lowest spill lowering it until it holds, bound 8; the level kept in the
store under the fine family's level number 0); every 128 m tile's final solve waits for the levels of its domain's lakes and
names them (`fine::l1::solve_l1_levels`, `Waters`: a lake node whose row stands at or over its lake's fine level is dry);
the 16 m water inside the 128 m water's reach (`fine::water::raster_water_within`, W16); FINE_VERSION 6, L2_VERSION 4.
Interims registered (DEFERRED, slice W2 item 8): a tile beside a lake solves twice on its first visit; a lake's rounds name
that lake alone; a base level through an 8 km chain to a lake outside the domain stays its 8 km word; no test run (B74).
- 2026-10-19 — THE OWNER'S LOOK AT FINE_VERSION 6 in the window, 14.5 km over the basin lake: *"Doesn't look believable"*
— flat smooth plates with straight edges beside the lake water, meeting it in an X. THE CAUSE (MEASURED): all 255 nodes of
the closed basin lake end their water (the 8 km world gives a closed lake's nodes no receiver); with the lake at its fine
level −2 721.25 m, the 162 nodes whose floor stands over it read dry and receiverless, so `Waters` named each a DRY END,
whose points under its row stay outlets at the smooth 8 km surface — a playa plate one node square wide. Reproduced on the
bench by the game's own path (`planet_stand water-game 3,97,21`: the 25 tiles around, 8 lakes in their domains, each lake's
rounds from the shared plain solves, the final solves, the ring finished and stitched): node-square plates and square
pieces of water south of the lake. A live store does not copy for reading (redb refuses the copy), so the bench path was the
proof. CURED (FINE_VERSION 7): a lowered lake's dry floor drains into its lake — its base level is the lake's fine level
(Powell), never a dry end (`Waters::lowered_base_m`; `standing_water_outlets`' dry end excludes a lake's floor); on the same
path the plates and the square water are gone, the former floor eroded like the land around (its curvature 11.4 m against the
land's 11.5 m; 9.5 m before). The lakes' levels on the path: the basin lake −2 002 → −2 721.25 m, the −341 m lakes → −731 and
−775.5 m, −1 312 → −1 529.5 m, −2 984 → −2 985.5 m, four hold (each after one round). Pictures:
`~/Downloads/voxeldust_lakes_2026-10-19/` (from above and from 14 km, before and after). STILL SEEN (older than this change):
small lakes with rounded or star-shaped shores (a lake's floor is the smooth 8 km surface under its level, B105 Q1 (b), so the
shore is that surface's contour), and broad smooth floors of the dry pockets (B114's parked basin defects).
- 2026-10-19 — RULING B116 BUILT (lint-clean, NOTHING RUN — no test, not yet in the window). THE FAR WATER'S CAUSES (read
in the code): from rung 13 up the client read the 8 km lakes (rungs 10–14 read the pyramid's level 1, 16 km blocks; each
rung above one level coarser) — the lake's 8 km level and a smooth interpolation of block means that mix lake floor and land;
on rungs 7–12 a coarse copy drew a place wet only where its MEAN GROUND stood under the water. PART 1 (no new data; FINE_VERSION
8): `fine::tile::class_mean_levels` — each coarse copy cell stands at the mean ground of its MAJORITY CLASS (the wet cells'
floor where at least half are wet, else the dry cells' ground), so the shore falls where half the finest cells are wet and the
depth under the water stays true for the depth law's colour (the design's "mean visible surface" would have made every
coarse copy's water depth nought, a colour step; the majority class keeps the same three values a cell carries). The client's
water rule unchanged. PART 2 (SL6 yes; PROTO_MINOR 41, an appended `BulkMsg::ArtifactLakes`, disc 9): `fine::far` — each 8 km
node under or beside a lake (MEASURED: 18 662 under, 25 089 beside) gets a row (wet share, water level, the wet cells' mean
floor; 9 bytes raw) folded from its finished 128 m tile (`tile_far_nodes`); the planet's shard lists every lake tile as idle
work after the tiles any view names (`fine_source`: `far_begin`, `far_fold`; a refused tile leaves the list), keeps the coded
list in its store (family 12, keyed by the fine input word) and sends it once to each gateway (`fine_ship`); the gateway keeps
it beside the realm's cache, outside `whole`, and serves it once to a session at minor 41 that holds the artifact; the client
folds each pyramid level from it by the majority class (`fold_level`: a block at least half wet stands at its wet floor and
holds the lake's level, else at its dry ground's mean — its own block mean less the wet part), replaces the folded blocks'
heights and water words, and builds again every far piece built before (`ChunkGeometry::far`, the lane's `far`); the far
water rule reads a folded block's level whatever side the fine node states (the sea's nodes keep the sea). Tests written:
the majority class, the far list's round trip, the block fold, the store key; NOT RUN (B74); the far emit, the gateway's lake
serving and the client's fold have none (registered).
- 2026-10-19 — THE OWNER'S FLIGHT ON FINE_VERSION 8 (B116 deployed): *"different rungs are a bit different and has some issues
during transition. They should be 100% seamless"* — water rectangles, white lines and pale patches as the eye came down.
THE CAUSE (MEASURED in the shard's and the client's logs): the far lake list was not whole (its 1 959 lake tiles were idle
work), and during the flight the backlog of tiles a view names rose 0 → 110, because the idle lake work held every solve
thread (a solve 20–30 s, not pre-empted); a piece whose tile had not arrived drew the ROUGH ground with the 8 km lake level,
up to 700 m over the lake's 128 m level, so the water stood as node squares (the rectangles) and their edges over the
ground (the white lines) until the fine tile came. TWO CURES (FINE_VERSION 9 with the dry pits): (1) a waiting piece draws a
lake only from the 128 m data — from the far list's folded block or node when the list is applied, else no lake at all
(`chunks.rs`, the sea sheet's fallback; the sea stays); (2) the idle work (the far lakes' tiles, the lakes' rounds, the far
copies) takes at most HALF the solve threads (`fine_source::IDLE_THREADS_DIVISOR`), so a tile a view names starts at once.
The price of (2) is near nought: MEASURED (`ps -M` on the planet's shard, 2026-10-19 12:20) the seven solve threads run
at 51–53 % of a core each, 3.6 cores together, while ten performance cores stand idle — the "utility" class of ruling B91
keeps them on the machine's four efficiency cores, so four threads do about the work of seven. THE SAME MEASUREMENT
EXPLAINS THE SLOW WARM-UP: a raw solve takes 17–32 s in the shard against about 5.5 s a tile on one bench thread (the full
count, B115 item 3); the far list's 1 959 tiles take about 2–3 hours at this rate. RULED B117 (the owner: "Default, low
priority"): the solve threads now run in the default class at its lowest relative priority (−15); MEASURED after the
redeploy, a raw solve 3.0–5.1 s. THEN THE SHARE RULE NARROWED: the 60 km stand over the basin named about 1 700 far copies
(the rough pieces 2 889 → 3 054, falling about 0.3 a second), which the half share held on four threads while three stood
idle; now any tile a view names (whole or for its coarse copies) takes every thread, and only the far lakes' tiles no view
names keep the half share (`fine_source::State::viewed`). NOT RUN (B74); the transitions on a fully loaded view are
measured next.
- 2026-10-19 — THE DRY HOLLOWS' PITS (FINE_VERSION 9; `docs/investigation/2026-10-19/lake_floor_design.md` §0.6): MEASURED
(`planet_stand dry-ends`) 6 584 of the home planet's nodes end their water on dry ground, 5 451 of them in 148 hollows of
more than one node (the largest 2 322); the fine level gave each such node a dry end's playa, so a hollow's floor stood as
node-square plates. NOW only the hollow's PIT (the steepest descent among its dry-end nodes, `l1::Waters::dry_pit`) keeps a
playa; the other nodes are land whose base level is the pit's floor (Powell). On the bench the smooth patches REMAIN where a
node's row stands only metres over its base level (its rise collapses to the floor): registered with B114's pocket floors.
- 2026-10-19 — THE RUNG PICTURES (step 3 of the owner's "100% seamless" request; headless `--capture --pilot`, nadir stands
over the basin at 60 / 120 / 240 / 400 / 560 / 800 / 1 120 / 1 600 / 2 250 / 3 200 / 4 500 / 6 400 / 9 000 km, each on both
sides of a rung change (`switch_m(r)` = 2^r × 917 m: 9→10 at 469 km, 12→13 at 3 755 km), each taken when no piece is pending
and the rough count stops; the far lake list whole: 43 751 nodes, 264 470 bytes). MEASURED so far: (1) rungs 7 → 8 → 9 → 10
(60 → 560 km, each pair scaled to one ground) keep the same lakes at the same places, their shores within 1–2 pixels;
(2) THE PALE PATCHES the owner saw are NOT a rung fault: the 128 m water map itself holds them (`planet_stand water-game
… 3,96,22`): the basin lake at its fine level −2 721.25 m stands only in the deepest parts of its SMOOTH 8 km floor (B105 Q1
(b)), a few to tens of metres deep, so the depth law shows the floor through it; where the 8 km rows hold a valley along one
node column (B82's straight valleys) the smooth floor's contour is a strip with two straight sides (node column 774: 3.2 km
by 20 km). Its cure is the lake floor design's (the drowned basin, `docs/investigation/2026-10-19/lake_floor_design.md`
§0.3); (3) THE HORIZON'S EDGE: at the 60 km stand 321 pieces 1 400–1 540 km away (past the 887 km horizon, kept for the peaks
behind it) stay on the rough ground — the client's skyline asks farther than the shard names fine tiles (B87's one rule
reads two reaches); off a nadir frame, seen toward the horizon; (4) A VIEW FROM HEIGHT NAMES THOUSANDS OF TILES for their
coarse copies alone (the 60 km stand about 1 700, the 400 km stand about 6 000 more), 8–15 minutes each on the seven
threads; until a tile lands its pieces stand on the rough ground. The home planet holds 138 624 tiles: about 25 hours on
seven threads to solve them all ahead (B86 item 6).
- 2026-10-19 — THE FAR LAKE LIST'S WAY TO THE CLIENT (the rung pictures, continued). SEEN: at 3 200 km (rung 12) the lakes
stand — a branching network and a lake about 400–500 km wide with an island; at 4 500 km (rung 13) nearly all vanish, the
large lake whole. MEASURED with two new instruments (the gateway logs the list cached whole and served to a session; the
client's dev state names each realm whose list it folded, `far_held`): the planet's shard keeps the whole list (43 751
rows, 264 470 bytes), the gateway caches it whole (9 parts) at the first view, and the client folds all its rows — but the
gateway served it only AFTER the session's fine levels, and only in a beat with budget left: the warm client got it about
70 s after login, when its pieces were complete. Until a client holds the list, rung 13 and up draw NO lake at all (the
pyramid's own water words hold none there), so every load shows the lakes vanishing at the 3 755 km change; the 4 500 km
picture was taken before the list came. CURES (the gateway, `artifact.rs`): (1) THE LIST FIRST — served once the session
holds the artifact, before any fine level (B86's far copies first); (2) a realm the session forgets (it leaves the picture)
clears its "list sent" mark, so its return serves the list again; (3) a re-drive after a shed send serves the list again
(it leaves in one beat, all parts at once; the client keeps the parts it holds). The picture script now waits for the
folded list too. NOT RUN (B74): no test of the gateway's lake serving yet (registered with B116 item (e)).
- 2026-10-19 — THE RUNG 12 → 13 CHANGE CURED IN THE CLIENT (two rules; client only, no world change): with the list
first, the lakes stand at 4 500 km as at 3 200 km, but rung 13 drew hundreds of DOTS of water over land rung 12 draws dry.
(1) THE FOLD BY THE MAJORITY CLASS (`fine::far::fold_level`): a block less than half wet holds no water (it carried its
lake's level before), the rule a fine tile's coarse copy follows; the same for a node the list names on the 8 km rows
(`chunks.rs`, a node at least half wet). The dots stayed — (2) THE CAUSE: a LAND node let the sea stand wherever its drawn
ground dipped under the sea's level, and beside the lakes under the sea's level (−200 to −1 800 m) the folded blocks'
true deep floors pulled the smooth rung-13 ground of the land around them under 0 m; CURED: a land node holds the sea only
when it touches a sea node (`sea_sheet`'s `coastal`), so the coast still follows the ground inside a coastal node and no
inland hollow holds the sea (the fine water map decides that nearer). MEASURED after (`/tmp/vd-w2-win/shots_v9d`, nadir
over the basin, the list folded at every picture): rungs 12 → 13 → 14 → 15 keep the same lakes at the same places; WHAT
STAYS: (a) the 12 → 13 change coarsens the water 4 × at once (rung 12 the tile's 4 km cells, rung 13 the pyramid's 16 km
blocks: the levels a far view holds), so lakes narrower than about 8 km thin out or break there; (b) the sea's far coast
moves 1–3 pixels at each change from rung 13 up (B116 item 3, registered); (c) the pale patches (the lake floor design).
- 2026-10-19 — THE OWNER IN THE WINDOW (the rung changes cured): *"I some areas where water should be on the same level,
this happens. The rest looks good, but the only problem is slow loading, but maybe we will work on the performance
optimization later?"* — a WALL OF WATER: one valley drawn at two levels 595 m apart, a stepped vertical edge between them.
THE CAUSE (MEASURED, `planet_stand water-game … 3,98,25`, `rows`): at the corner of four 128 m tiles (node (792, 199) of the
blue lake 4669015) the solve of tile (98, 25) filled a deep valley (ground −741 to −833 m) with the green lake 4687251 at
−136 m, the solve of tile (99, 24) — whose domain does not hold the green lake — with the blue lake at −731 m; the corner
rule's cut joined them. The green lake's rounds had read rasters with the blue lake at its 8 km word (−341 m); the blue
lake's fine level eroded its former floor into valleys, and in the FINAL raster of (98, 25) the green lake passes at
−549 m (and lake 4683601 at −415 m under −192 m). THE CURE (B115's law over all the lakes at once, FINE_VERSION 10): a
round names the other lakes at their settled levels, and a final raster that shows a lake passing under its level reopens
it; on the bench (`water-game … joint`) one more pass settles it: the green lake drains whole (its 8 km floor stands over
the pass), its basin becomes land graded to the blue lake, no two levels touch. THE LOADING SPEED registered for the
performance step (the owner's word): a tile 3–5 s on the solve threads, a view from height names thousands of tiles for
their coarse copies, the whole home planet about 25 hours of solves (B86 item 6's advance calculation).
- 2026-10-19 — THE LAKE FLOORS ON THE BENCH (the owner: "Lake floors"; one local commit before it, e7a5298): the drowned
basin on today's laws (`lake_floor_design.md` §0.7) — its flat plate cured by a drainage tree inside each drowned lake
(`l1::Waters::drowned_receiver`, `l1::drowned_exits`; bench only, the game's rule unchanged); from above every lake fills
eroded valleys with branching shores (the pale films and the rounded blobs gone), the basin lake keeps −2 002 m; from 14 km
the ridges between the arms are steep with evenly spaced coves. The owner's look owed before any world change.
- 2026-10-19 — RULING B118 BUILT (FINE_VERSION 11; lint-clean, NOTHING RUN — no test): THE DROWNED BASIN IS THE GAME'S
LAKE FLOOR (`fine_source::GAME_RULE = OutletRule::Drowned`): every lake's basin is land draining along the lake's tree to
its deepest node (`l1::Waters::drowned_receiver`, `l1::drowned_exits`), the water map floods that eroded ground at the
lake's level; the lakes together (B115, FINE_VERSION 10) unchanged. Deployed with stands over the basin for the side view.
- 2026-10-19 — THE OWNER IN THE WINDOW ON B118 (three pictures): *"The shores and not deep places have those weird effects.
Plus underwater nothing is rendered, that prevents going underwater in the future. Also, are we sure that we correctly
applied the shores formation?"* THE CAUSES (read in the code): (1) SHALLOW WATER AS A TWO-TONE PATTERN — the sheet is
opaque and coloured by each vertex's depth (B109); under a few metres of water the drowned land's 16 m relief (gullies and
spurs a few metres high) turns into sharp teal and dark-blue patches; (2) UNDERWATER NOTHING — every ground triangle more
than one extractor step under the water is cut where a sheet is drawn (`sea_sheet`'s `deep`; the step is the cell's
128th, 8 mm at rung 0, so near the eye nearly the whole floor goes), the sheet has no underside and the water no medium
seen from inside, so under the surface the eye sees the sky through the floor and the chunks' skirts stand as pillars;
(3) THE SHORES' FORMATION — the drowned basin is a FLOODED RIVER LANDSCAPE (the land eroded down to the lake's deepest
node, then flooded): a young reservoir's drowned valleys and steep spurs. A long-lived natural lake's shore follows three
laws not applied: the rivers graded to the LAKE's level (Powell; B105 Q1 (b) had it, B118 does not), the floor filled by
SEDIMENT with deltas at the river mouths, and the WAVES' shoreface (an equilibrium profile and smoothed headlands and bays,
driven by the wind and the fetch). Also seen: a square of uniform deep water at the basin's pit (B118 interim (b4)).
- 2026-10-19 — RULING B119's RESEARCH AND SHORT DESIGN (`docs/investigation/2026-10-19/lake_shore_laws_design.md`): two
research agents (the laws with their formulas and calibration bodies; the landscape and terrain models' lake floors, deltas
and shores). The base level at the lake (Powell 1875; Davis 1902), sediment focusing to a flat deep floor (Lehman 1975;
Hilton 1985) and the wave-built shoreface (Bruun/Dean `h = A·y^(2/3)` to Hallermeier's closure depth, the waves from the
wind and the fetch) are EQUILIBRIUM forms that need no age; deltas and the plan's smoothing need a lake's age the rows do
not hold. Proposed: Part 1 the rivers end at the lake (a second land solve per lake tile), Part 2 the focused floor and the
shoreface, Part 3 (deltas, smoothing) at the next generator change with a lake-age byte; the grain size by the river's
Shields competence at the mouth. The owner's answers owed (Q1–Q3).
- 2026-10-19 — RULING B121 BUILT (lint-clean; NOTHING RUN but the home planet's first solve on the bench): GENERATOR 28 /
ARTIFACT KEY 29 / ARTIFACT_VERSION 10. The 8 km solve keeps each node's time its water rose (`MacroSolve::lake_since_yr`,
marked at each pass's end: under its lake's water — its flood level over its ground, off the ocean — or forgotten) and the
rock its basin fill laid in it since (`MacroSolve::laid`, each sweep's rise around the basin deposit, B51's own fill); the
artifact keeps the records of the nodes under a lake at the present (`artifact::LakeRecord`: the age in kyr, the laid rock
in quarter metres), stored as one row (`built_store::artifact_lakes_key`, family 13), folded into the digest, NEVER shipped
in a tile (no SL6). The wind's Step 1 (B113) is solved first here. OWED: the pins (the home artifact digest, the golden rows)
recorded again — a test run, the owner's word first (B74); the bench file reads its older form as "no lakes".
- 2026-10-19 — GENERATOR 28's FIRST SOLVE READ (2 712.7 s on 12 cores; the sea 3 660 m, land 21.7 %; the world moved from
generator 27 by the wind's Step 1: the land's height moved 47 m at the median). THE LAKE RECORD's DEFECT MEASURED: half the
record's nodes (8 094 of 16 445) stood under less than 1 m of water, and 91 % of them read the youngest age (250 kyr) and
no laid rock — the mark read `z_flood > z`, so every node the deposit had filled up to its lake's level counted as dry and
forgot its age and its rock (the deposit is B51's fill: it fills each lake node up to the level and passes the rest on, so
a filled node is the 8 km delta's top). CURED (no world change, the record only): a node is its lake's while it stands AT
OR UNDER the level of the water body that covers its depression (`lakes::Lakes::body_level`, kept by the last budget of
each pass in `MacroSolve::lake_level`), under the water or filled by rock up to it; the record holds those nodes. Solved
again (2 650.8 s): the rows byte for byte the same, the record 16 445 → 23 353 nodes (6 908 filled up to the level); the
nodes under less than 1 m of water now hold their rock (laid 0: 91 % → 28 %; median 13 m, 90th percentile 295 m); the
ages' 10th / 50th / 90th percentiles 250 kyr / 563 kyr / 10.6 Myr. World file `/tmp/vd-fast/home28c.art`.
- 2026-10-19 — PART 3 ON THE BENCH (ruling B121; `l1::OutletRule::Deltas`, `l1::bedrock_view`, `l1::delta_fans`,
`l1::competence_m`; `planet_stand water-game … deltas`): the 128 m tile is solved as the drowned basin on THE BEDROCK
(each record's laid rock taken off its row; a filled node given its lake's word), and the rock is laid back as DELTAS: each
lake's rock in the domain shared among its rivers by their water, each share a delta from its mouth — its top at the
lake's level (Gilbert 1885), its front at the angle its grain rests at (the Shields competence at the mouth by Soulsby &
Whitehouse 1997: sand and gravel at 35°, mud at 10° by Adams et al. 2001), reaching only through the lake's water and
over earlier deltas' tops; a share too small for the whole front fills the floor at its foot first; the rock a water has
no room for runs on down the drainage to the next water. MEASURED at the old lake (face 3, tile 126,12; 10.6 Myr, 473 m
laid on average; the record before the cure): the rock laid equals the records' to 0.001 %, every share finds room; from
above today's spiky drowned valleys become smooth shores with flat delta plains filling the arms. FOUND ON THE WAY: the
waves' forms need far less than the youngest lake's age (a barrier forms in months, Pyramid Lake; a wave-cut bench limits
its own width, Anderson, Densmore & Ellis 1999), so the age decides the deltas only; the waves' shore is an equilibrium form.
- 2026-10-20 — PART 3 ON THE CURED RECORD (`home28c.art`; four places, each under B118 and the deltas; `lake_shore_laws_design.md`
§5): the old lake (face 3, tile 126,12) — smooth shores and delta plains in the arms, the lake at its 8 km word (−2 214 m)
where B118 drains it to −2 429 m; the basin lake (3,95,23) — −955 m against B118's −1 516 m (the word −900 m), bays closed
by plains; the deep lake (5,2,103) — the branching drowned valleys become flat valley floors at the lake's level; the
shallow lake (1,40,88) — no water under either rule (its rows stand under 1 m of water, so the 128 m level reads them
dry). The rock laid equals the records' to 0.001 % on every tile but three at the old lake (11–125 km³ with no room in the
domain). THE PRICE MEASURED: the rock moves between 8 km nodes (at the old lake the record nodes' means a median 253 m
under their rows, the plains up to 547 m over them; B118 ±220 m); the far rungs read the 128 m truth through the far
lake list. New bench modes: `planet_stand lake-views`, `delta-views` (views from a square's dumps). The owner's look owed.
- 2026-10-20 — RULING B122 BUILT (FINE_VERSION 12; clippy clean, NOTHING RUN — no test): THE DELTAS ARE THE GAME'S LAKE FLOOR
(`fine_source::GAME_RULE = OutletRule::Deltas`; the planet's shard keeps `Ctx::bed`, the bedrock view made once per world
version, for the 128 m solves, the lakes' levels and rounds and the far lake list; the reach and the 16 m level read the
rows the client reads). DEPLOYED to slot 22: the cured generator-28 world stored for the home planet (`store-put`
`home28c.art`); the other planets' generator-28 first solves run in their shards; three stands over the deltas
(accounts 1000 the old lake, 1001 the deep lake, 1002 the basin lake; 300 m over the water, 10–22 km from the largest
delta top, `/tmp/vd-w2-win/poses_p3.txt`). The home planet's far lakes: 1 378 lake tiles.
- 2026-10-20 — THE OWNER IN THE WINDOW AT THE OLD LAKE: *"I stuck on the loading screen, it showed full load of chunks, but
loading screen did not disappear"*. MEASURED (the client's own screen diagnostic): the screen waited 12 minutes on rung 7–10
pieces still on the rough ground, their 128 m tiles (NegY/120…126/22–23, about 640 km out) not yet solved — the shard's
tiles took 4–33 s each beside two far planets' generator-28 first solves (still running after 10 h). TWO DEFECTS: (1) THE
BAR COUNTED A PIECE ON THE ROUGH GROUND AS DONE (it read every piece built while the screen waited for their tiles) —
CURED: a piece counts only on its fine ground (`ChunkLane::is_rough`, the stand-ins too); (2) the home planet's shard ends
when its last occupant leaves, so its lake work (1 218 reasons) stopped with the window — registered beside B86 item 6.
- 2026-10-20 — THE OWNER AT THE DELTAS (five pictures): *"Shores are not believable, but the rest is ok"*. TWO CAUSES:
(A) NEAR THE EYE, THE 16 m LEVEL — a delta's top stands exactly at its lake's level, the 16 m law's detail put half its
cells under the water, the 16 m water spread through them only inside the 128 m column rule's band, and beside the band
stood dry ground under the same level: walls of water along 128 m cell edges, rectangles and blue specks. MEASURED in the
stored 16 m tiles at the pictures' node (face 3, node 1008,100): 988 wall sides (water beside dry ground under its level).
CURED (16 m version 5; rulings W6 and W16): where the 128 m sample at a 16 m cell holds no water and a water stands beside
it, the cell's ground is held at that water's level. (B) AT 128 m, THE DELTAS' CONES — every gully mouth (up to 14 593 a
tile) built a cone about itself: rows of round scallops and small circles. A "shallowest water first" infill per node was
TRIED and REFUTED (a drowned valley landscape's shallowest water lies over the drowned ridges: it built plains in the
lakes' middles, rings of water around them, and kept the branching arms). CURED (FINE_VERSION 13): only a river the width
law makes at least a cell wide builds a delta (none at the old lake); the narrower streams' rock is the lake's SHOREFACE,
a band of one reach from every shore point, its top at the lake's level, its front at the lake's largest river's grain —
the narrow arms fill, the shore runs smooth; the rock laid equals the records' (tile 126,12: 771.691 of 771.691 km³).
- 2026-10-20 — THE SHORE'S EDGE (headless stills at the old lake stand on FINE_VERSION 13 / 16 m version 5): the band ran
smooth in plan, but near the eye the shore stepped in right angles — the 16 m hold raised whole 128 m samples (8 × 8 cells
of 16 m). CURED (16 m version 6): the hold reads the 128 m DRAWN ground at each 16 m cell (W6: the finer detail never
carries the ground across the water relative to the coarser), so the 16 m shore follows the coarser ground's own crossing.
TRIED AND REFUTED: a top rising inland at its streams' grade (the water-weighted mean of their last links, 0.13–0.40 on the
old lake's mountain shore) — the band became an embankment up to 400 m over the lake; a sediment top stays at the level.
KEPT (FINE_VERSION 14): each lake's grain from that mean grade (a river entering at a domain's rim had read a slope of
nought, so mud). Seen and unexplained: pale flat strips on the open water from 300 m up — no island and no flat dry ground
under them in the stored 128 m and 16 m tiles (a drawing matter, to measure).
- 2026-10-20 — THE OWNER: *"There are still a lot of places like this - squared shores (maybe we need to restart server?)"*
— a restart changed nothing (*"Nope exactly the same"*; the gateway had replaced its tiles at every shard start). MEASURED
headless at the owner's picture place (account 1003, the capture's probe): the dark square regions hold NO ground pixel —
the client draws WATER there and cuts the ground under it. CAUSE: the delta tops and the shoreface band stood EXACTLY at
the lake's level, so a centimetre of rounding decided wet or dry and whole 128 m blocks of plain (the column rule's reach)
became sheets of water, the 16 m dips blue specks in them. CURED: the tops stand at their river's BANKFULL stage over the
level (the channel law's depth for its water; a delta plain is built by the floods that overtop its banks) — FINE_VERSION
15 (the old lake: 0.2 m, its main stream small); the 16 m hold keeps a held cell at the 128 m drawn ground under it,
never at the level (16 m version 7).
- 2026-10-20 — B123's TWO DRAWING DEFECTS. (1) THE PALE FLAT STRIPS ON THE FAR WATER — MEASURED headless at the old lake
stand (account 1000): 3 644 pale pixels 2.5–3.1 km out, in one rung-4 piece's footprint (NegY 8330,834); with the whole
floor drawn (`VD_TERRAIN_SPLIT_DRAWS=2`) the strips showed the lake's floor, so the WATER was missing there. CAUSE: the
draw's occlusion (ruling B89) judged a column by its ground's peak alone, so a rung-3 column of the lake whose floor stands
deep under the water was hidden behind the near shore — its water with it; rung 4 draws no ground in rung 3's territory and
the floor beyond is cut under its water, so the ray met nothing and the sky showed. A new measurement's switch
(`VD_TERRAIN_NO_OCCLUSION=1`) took the strips away (0 pale pixels). CURED: ONE water rule (`chunks::WaterReader`, the
sheet's own, moved out of `sea_sheet`), read at each column's span samples; the skyline and the occlusion judge a column
by the higher of its ground's peak and that water (`ladder_view::column_water_top_m`); the wall a column raises stays its
ground's floor. After: 0 pale pixels with the occlusion on; it still hides 835 pieces at the stand (1 209 before). TWO
SMALLER DEFECTS FOUND ON THE WAY, CURED: the skirts were added after the cut deep floor, so the renderer's "leave out the
last `floor_cut` triangles" dropped every skirt of a piece over water and drew as many deep-floor triangles (now the
skirts go in before the cut floor); the water's material masked at alpha 0.5 while its alpha carries the depth, so every
water pixel under half a metre deep was dropped (a hole over a cut floor at rungs 0–5, and the shore 0.5 m short
elsewhere; now the water is opaque after the waves read the depth). TRIED AND REFUTED: the earlier try at the water top
from the pyramid's block words (no change; the sheet reads the fine water map at these rungs). Picture:
`~/Downloads/voxeldust_lakes_2026-10-19/part3/pale_strips_before_left_after_right.png`. (2) THE LOADING SCREEN — after the
earlier two cures (the bar counts a piece done only on its fine ground; a far body whose world has not arrived is not
waited for) the screen closed in all three window runs, after 1 min 51 s, 2 min 5 s and 3 min 36 s; the waits before it
are pieces on the rough ground whose tiles have all landed, rebuilt at the lane's pace (17–40 such pieces for up to a
minute), registered with the loading speed (DEFERRED, the loading screen entry).
- 2026-10-20 — THE COMMIT'S CHECKS (the owner: *"Pins, then commit"*): `vd-client`'s unit tests 408 of 409 passed; the
one red (`artifact_book::a_fine_tile_is_assembled_held_and_read_and_a_chunk_waits_for_it`) was older than this work — its
far copies were built in the levels form without water, which the client stopped reading at slice W2; brought to the
water form, all 409 pass. The pins next: the one-core golden record, then the artifact pin on all the cores.
- 2026-10-20 — GENERATOR 28's PINS (ruling B122 item 3, at the commit): the one-core golden record solved the home planet
in 11 968 s and pinned digest `[0xddad33b972ca7ebb, 0xfcb3cec06fe711ba]`, `HOME_IDENTITY_MEASURED` 0x37cf3d0a57f5fe0c,
the sea at 3 660 m (generator 27: 3 666 m) and the ocean share 7 728 (7 724); the golden fields written again. The
artifact pin then solved the home planet on all 14 cores in 2 796 s: the same digest, GREEN (the sea 3 660 m, the ocean
77.28 %).
- 2026-10-21 — THE LOADING SPEED (the owner: *"the game is slow … on the fast speed the game can't load in time … we
don't sacrifice the quality"*; worktree `perf`, NOT committed). The walker's stand 3.2 km over the home belt, a warm
planet with its tiles stored, the headless capture client (`VD_LOADING_SCREEN=0`), the time until "the ground in view is
complete": **149 s → 73–93 s** (the same 15 252 pieces drawn). The pictures at the stand: the new client against the old
differs by at most 4 levels on 1.7 % of the pixels — the same as two runs of the old client against each other (the
dither). What changed, each measured by itself:
  (1) THE PIECES BUILD ON 45 % LESS CPU, THE SAME BYTES (`chunk_bench`: a recording of the login's artifact parts
  replayed through the client's receiver, the descent and five builders; 13 257 pieces hashed one by one — 13 204 the
  same, the 53 others EMPTY pieces whose rough/coarse marks are now false): the surface extraction scans each row's rock
  as bit masks; a 16-sample fine read from one tile; the vertex position summed without a list and a sort; each column's
  own tubes; an empty piece reads no parent mesh; the sealed-hollow scan short-circuits; and ONE COLUMN PASS A COLUMN AND
  GROUND shared by every slice and parent (`ChunkLane`'s `ColumnCache`; 13 257 pieces stand in 7 392 columns). MEASURED:
  12.3–12.9 → 6.8–6.9 ms of thread CPU a piece, 351–369 → 674–685 pieces a second on five builders (the cluster down);
  in the login 27.9 → 13–15 ms a piece of wall. The world's identity test
  passes (the golden chunks unchanged). TRIED AND REFUSED: the caves left out of the drawn mesh (368 drawn pieces change).
  (2) THE GATEWAY HANDS A SESSION TWO MEGABYTES A BEAT, NOT ONE (`ARTIFACT_BYTES_PER_BEAT`, half the transport's retry
  buffer): a login at this stand is 121 MB (99 MB of fine levels), ruling B86 item 8's estimate was 10–15 MB. Every tile
  landed at 44 s against 82 s; 3 400–3 600 pieces built on the rough ground against 4 300–4 600; nothing shed. TRIED AND
  REFUTED: every tile's far copy first (the client's own coarser-rung-first order) — 5 300–7 000 rough builds and
  97–103 s, since most pieces are near and read the near tiles' finest levels; the nearest tile whole first stays.
  (3) THE REQUEST WALK of a landed ladder runs only when its set or its lane changed (15 ms of every frame at a still eye).
  (4) A DEFECT THE FASTER BUILDERS SHOWED, CURED: a descent cut later can come to want a stand-in already drawn and
  covered; it stayed a stand-in for good, and the login's screen, which waits for no stand-in drawn, never went (five
  logins of six). A covered, sunk stand-in the ring wants is now its ring's own piece (drawn the same: its sink's
  weight is one). A per-body diagnostic names what the screen waits for. TRIED AND REFUTED: the field-changed descents
  paced to four a second (no measurable gain over four logins).
  (5) A TRANSPORT DEFECT FOUND, NOT CURED (DEFERRED D-11): three of seven logins of a client restarted under the same
  node id 12 s after the last was killed while being served received no artifact part for minutes (the gateway's lane
  full, every send shed) — a never-going loading screen for a player who restarts quickly.
  (6) THE SHARD'S 128 m SOLVE reads each lattice point's direction once for the Poisson points' radii (a cell's radius
  read its own point and its two next ones, its neighbours' own; the directions were a quarter of a tile's solve): the
  same digest on every tile solved (`fine_bench`), 2–7 % faster a tile (4.1–4.2 → 3.9–4.1 s with the cluster beside it).
  THE FLIGHT, SIMULATED (`chunk_bench --sim-flight`: the stand loaded whole, then the eye flown along the face's axis at
  3.2 km with the stand's tiles held — the builders and the descent only, no delivery, no ask bound): the five builders
  keep every urgent piece resident at 100 and 300 m/s; at 1 000 m/s 630 urgent pieces are missing on average (the
  builders saturated at ~560 a second), at 3 000 m/s ~2 600. A descent takes 77–124 ms, one a realm at a time.
  THE TESTS RUN (B74: only the touched crates): `vd-client` 412 of 412; `vd-terrain`'s touched modules (extraction,
  position, the fine read, the chunk, the lattice, the points, the digest) 70 of 70; `vd-connection-plane` 283 of 284 —
  the one red (`a_peer_below_the_protocol_floor_is_closed_with_the_floor_named`) is older than this work (main's floor
  is 40, the test's text 36); in the crate-wide `vd-terrain` run (stopped after 330 tests for the slow solve tests) one
  red older than this work too (`fine::tile::…a_water_record_carries_its_planes_back…`: the tile coder, untouched here).
  OWED: the owner's look in the window (the frame and a fast flight); a real flight measured (the moving-eye gate needs
  its own first solve); the coverage of the touched Tier-A crates (HR5, not run); an adaptive pace (on a link under
  about 34 Mbit/s the stated two megabytes a beat overrun it); the descent (the skyline's trigonometry 58 %) and the
  drainage tree (a quarter of a 128 m solve) as the next speed levers.
- 2026-10-21 — THE LOADING SPEED, SECOND ROUND (the owner: *"Continue with optimisations. Don't compromise quality."*;
NOT committed). The same stand and measure: **73–93 s → 58–63 s** (a slower first login after a cluster restart, up to
79 s, as before); the pictures at the stand within the same 4 levels on 1.6–1.8 % of the pixels as two runs of the old
client. (1) A JOB BUILDS ON THE NEWEST GROUND AT ITS START (`ParentCache::view_for`): a piece asked while its tiles
were missing was built on the rough ground although they had landed while it waited — rough builds 3 400–3 600 →
1 200–1 500 a login, builds 22 400 → 18 900. (2) THE GATEWAY'S PACE IS RULING B86 ITEM 8's FIVE MEGABYTES A SECOND
(2.5 MB a beat): every tile at 37 s against 44 s; nothing shed. (3) THE WHOLE 128 m RING BEFORE THE 16 m LEVEL, the
shard's own order (ruling B95) and the way-in design's "the coarser level first": in a fast flight the 16 m tiles a
beat names outgrow the beat from ~8 km/s at 3 km up and starved the ring behind them (the mid and far ground on the
rough 8 km field); the login unchanged in time (about 1 500 more pieces built on the 128 m ground first). NOT FLOWN — a
flight on the dev cluster needs a planted hull and its boarding. (4) THE SKIRTS' EDGES SORTED, NOT MAPPED, and the
normal's candidates measured once: 6.8–6.9 → 6.0 ms of thread CPU a piece, the same bytes (760 pieces a second on five
builders against 350–370 before this work). TRIED AND REFUTED: the cave lattice built only when a halo cell reads it
(no gain; the core reads it anyway); a 1 GB parent cache (−4 %, not worth 768 MB). REFUSED: the caves skipped where the
surface crosses the box (a cave cell beside open air on a steep slope moves a surface vertex: not exact). (5) THE
RESTART STARVATION CURED (DEFERRED D-11): a superseded learned lane bounced the node unreachable, ending its successor's
session, and could replay the dead process's window into the successor; a mesh test reproduced it, and the restart
stress showed it gone (1 starved of 9 before, 0 of 39 after).
- 2026-10-21 — THE SPEED WORK, THIRD ROUND: THE GROUND'S VERTICES AND WHAT THE FRAME PAYS FOR (NOT committed). BUILT, each
exact: (1) THE SKIRT'S EDGES BUCKETED by their lower vertex (a counting sort, the same order) and (2) ONE SKIRT BOTTOM A
BOUNDARY VERTEX AND A WAY (the edges that meet at a vertex and hang the same way share its bottom): the stand's drawn
vertices **54.2 M → 51.2 M** on the bench (62.5 M → 59.0 M held in a login) with every piece's triangles the same — the
bench's `--soup` hash (each triangle as its corners' attributes, the list sorted) equal on all 13 257 pieces; (3) a
vertex's water at its piece's rung READ ONCE for the river's tint and the sea sheet; (4) a realm with no chunk to
upgrade asks none (`ChunkLane::may_upgrade`). The builders: **6.0 → 5.2–5.4 ms of thread CPU a piece** (834–878 pieces a
second on five builders, 351–361 at the start of this work). MEASURED, THE FRAME (headless 1284 × 720, the walker's
stand after the load, `VD_GPU_CLOCK=passes`): the GPU frame 68–73 ms — the picture's main pass 27–35 ms, the capture's
probe pass (headless only) 21–23, the sky 4.5; under the window's default (the reconstruction at 0.67) its depth prepass
another ~14 ms. THE MAIN PASS PAYS FOR VERTICES: a quarter of the pixels −17 %; half or a quarter of the triangles over
the same vertices barely moves it; twice the draws does not move it; the frustum culling works (76.5 ms without it); the
engine's GPU occlusion culling (`VD_OCCLUSION`, tried and REMOVED) saves nothing here; ~0.3 ms a million vertices held
over a fixed ~17 ms. THE LEVER IS THE TIER RULE (ruling T7 rule 3: a rung hands over no nearer than where its cell is
one pixel). The step census (`chunk_bench --step-census`: each piece's handover step, its vertices' largest `|morph_m|`)
finds only 802 of 9 559 drawn pieces nearer than where their OWN step falls under the ladder's tolerance (one coarser
cell); and with the reference pixel ×1.5 / ×2.0 (a temporary build, NOT kept): 6 823 / 3 954 pieces against 15 252,
28.5 M / 16.9 M vertices against 59.0 M, the main pass 29 / 22 ms against 35, the login 32 / 26 s against 56.5 — BUT THE
PICTURE CHANGES (9 % / 17 % of the pixels by more than 8 levels): the mountains' fine creases and gullies soften,
because the ground's shading detail IS its geometry (no texture). JUDGED A QUALITY LOSS — not adopted; THE OWNER'S CALL
(a detail texture or normal map would let the vertices go without the look; part of the look's own step). A READING:
the 16 m ground breaks `curve_step_m`'s premise (`chunk_bench --curve-census` on the stand's 56 whole 16 m tiles: a 16 m
step steeper than tan 35° in 10.7 % of the steps, the steepest 5.78; second differences to 31 m against the bound's
22.4 m) — inert today (rungs 2–3 hand over by the tier rule anyway, rungs 0–1 are not drawn), registered. AN INCIDENT
(this session's own mistake): a `taskpolicy -b` over an `lsof -t` whose file argument came back empty put every process
of the owner's login in the background for ~35 min (every measurement then 5× slow, discarded); all were restored with
`taskpolicy -B`. THE TESTS RUN: `vd-client` 415 of 415 (two skirt tests' counts follow the shared bottoms; a test of
`may_upgrade`); `vd-io-prod` 175 of 175 with the restart test.
- 2026-10-21 — THE DESCENT THREE TIMES CHEAPER (the speed work, NOT committed): (1) THE SKYLINE'S RAYS FROM A TABLE (each
ray's direction computed once with the same calls) and A WALL THAT CANNOT SHOW IS NOT RAISED (a column's highest possible
elevation over its distance range, `RAISE_SKIP_MARGIN_RAD` under the lowest wall over its rays: no ray would rise);
(2) A PROVISIONAL SPAN IS READ AGAIN ONLY WHEN THE ARTIFACT CHANGED (its head digest and epoch; every part a cache takes
bumps its epoch). MEASURED (`chunk_bench --fly`, the hash of every descent's whole wanted set the same as the original
code's): the walker's stand 77–93 → 27–28 ms a descent; 50 km up 65 → 18 ms; 600 km up 44 → 9 ms. In the bench's
simulated flight at 1 km/s the descents run three times as often (501 against 174 in 20 s) on the same builders and
the urgent gap falls 518 → 456; the login unchanged (the descent never bound it). Tests: `vd-client` 417 of 417 (a
skipped wall, the skip's bounds against brute force, the span read again only on changed content).
- 2026-10-21 (evening) — THE FINE TILES BY THEIR OWN CELLS, AND SENT AHEAD WITH THE SPEED (ruling B86 item 4; the owner:
*"Please proceed with required optimisations, no quality degradation"*; NOT committed). (1) THE NEED RULE NAMED BY A
SQUARE ONE TILE TOO WIDE: `fine_needs` named every tile with a node in a square of nodes one whole fine tile past each
level's reach (64 km at the 128 m level). MEASURED (`chunk_bench --fine-census`: the tiles the stand's pieces and their
parents read, each at its level, against the names): at the walker's stand 72 tiles of the 128 m level named whole and 26
read whole, 90 of the 16 m level and 25 — the whole tiles were most of a login's fine bytes. NOW a candidate of the same
square is named when its own CELLS come within the level's reach (`tile_least_m`: the chord to the tile's centre less
its farthest corner — the tile's edges are great circles, so a lower bound that never names short), and the reach's
margin is what a chunk truly reads past the ask edge: a 2 × 2 group of the rung's parents (`PARENT_GROUP_EDGES`, one and
a half chunk edges — MEASURED with one chunk's diagonal 22 km over a face's edge: three far copies 1 460 km out that
rung-12 parents read were named short) and the read's stencil (`STENCIL_CELLS`, four cells). CHECKED at nine eyes (the
stand, 50 km, 600 km, two face edges, a cube corner, three more): the gateway's rule and the shard's own (its ground ±
the level's law) leave no tile short of any read; at the stand 43 tiles of the 128 m level named whole (was 72) and 45
of the 16 m level (was 90). (2) THE RULE'S COST: each tile's nearest-first measure was recomputed in every comparison of
the sort (a node's direction each time) — one call 15 → 0.7 ms at the stand, 24 → 1.5 ms 50 km up, 74 → 10 ms 600 km up,
the same order; the gateway makes it every beat for every view and the shard on its tick. (3) SENT AHEAD WITH THE SPEED
(B86 item 4, the way-in design §4.1; SL7: the parent authors the velocity, so warming ahead needs nothing told to it):
the gateway reads the avatar's velocity off the frame it reads the eye from, and for every other drawn realm the realm's
row's velocity reversed (`session_motion`, one formula); besides each session's view of a realm it states the views
where the eye will stand over the stated lead (`FineLead::STATED`: 4 s, at most eight views) one least fine reach
apart (`fine_reach_least_of_head`: the 16 m level's whole reach low over the ground, ~20 km; a 128 m level's from
orbit) — the shard names, solves and answers them by the one rule, the session's own view first; the gateway keeps and
serves them the same way (the needs merged as the shard merges them). No wire arm, no new data (views exist). NOT FLOWN
— this worktree's slot holds no hull; unit tests state the views and their order. MEASURED, THE LOGIN AT THE STAND (the
cluster up on each pair of binaries, warmed, the far solves backgrounded, `VD_LOADING_SCREEN=0`, recorded): the old
binaries 60.8 / 58.5 s, 160 MB a login (144 MB of fine levels), every tile at ~38 s; the new 52.4 / 54.5 / 52.5 / 52.5 /
52.4 s, 93–112 MB (77–96 MB fine), every tile at ~26 s; builds 22 520 → 20 610, rough pieces rebuilt 5 398 → 1 561–3 508;
the picture after the load the same (old against new: at most one level on 0.01 % of the pixels, as two old runs). The
login is now the builders' (20 600 builds after the tiles). ONE OF FIVE NEW LOGINS STALLED its delivery at 20 s (4 260
tiles, trickling) and finished on the 128 m ground with the 16 m level's mid copies missing — not seen again in four;
its cluster logs were reaped with the cluster, the next runs keep them (registered, DEFERRED). Tests: `vd-terrain`'s
rule (the lower bound against sampled cells on four eyes and both tile sizes; the rule's names, levels and order; the
least reach), `vd-connection-plane` 288 of 289 (the one red the old floor text) with the views ahead, the eye's velocity,
the merge and a moving session's wants.
- 2026-10-21 (late) — SEND-AHEAD MEASURED IN A DELIVERY MODEL, ITS ORDER CURED; TWO BUILDER TRIES REFUTED (NOT committed).
(1) THE MODEL (`chunk_bench --deliver-flight V S LEAD --latency-beats N`: the eye flown at V along a face axis from the
walker's stand; each half-second beat the gateway's own rule names the session's view's tiles — and with a lead the views
ahead — and serves them in order inside the beat's 2.5 MB at the login's measured record sizes, landing N beats later;
every tile stored at the shard; each second the urgent pieces whose own tiles have not landed are counted). OVER STORED
GROUND NO URGENT PIECE EVER LACKS A 128 m TILE, AT ANY SPEED (20 km/s included): what lacks is the 16 m level near the
eye, so those pieces stand on the 128 m ground (final, less detail), never the 8 km rough ground. With a second's latency
nothing lacks up to 6 km/s; from ~8 km/s the ruled pace (B86 item 8's ~5 MiB/s) is full and the 16 m level falls behind
(854 urgent pieces at 10 km/s, 3 476 at 20 km/s). (2) THE VIEWS AHEAD MERGED BY "THE FIRST PLACE, THE FINEST LEVEL"
HURT: a tile a view ahead read whole was pulled whole to where the session's own view had named it coarse — at 8 km/s
299 urgent pieces lacking against 13 with no lead. CURED in both hosts (`gateway::artifact::merge_needs`,
`vd_sim::stub::fine_ship`): each view's needs after the views before it, a tile again only for a finer level, so a view
ahead never moves a need of the session's own view. MEASURED after: 0 at 6 and 8 km/s, 720 against 854 at 10 km/s,
3 342 against 3 476 at 20 km/s; over unsolved ground the views ahead also start the shard's solves a lead early.
(3) TRIED AND REFUTED, REVERTED: a builder putting back once a job whose tiles had not landed (behind its class's jobs
whose ground is here) — logins at the stand 20 729 / 20 745 builds against 20 514 / 20 604 and the same times: when the
builders reach those pieces nearly every waiting job lacks its tiles, so the wait only reorders them; and a dry piece
skipping its per-vertex water reads (a tile's dry levels flagged) — every piece the same to the byte, but no speed: a
64 km tile here always holds some river cell. (4) THE BYTES' NEXT LEVER, THE OWNER'S CALL (ruling B83 chose the coder):
the login's 96 MB of fine levels are heights 69 MB, the water-level planes 8 MB (almost all one value) and the wet
shares 18 MB (85 % nought at the finest level); the adaptive Rice coder spends at least a bit a sample, and a run mode
(JPEG-LS's own, whose regular mode B83 took) would code those planes' runs — about 14 MB (15 %) less a login, a record
form both hosts read anew (PROTO_MINOR) and the stored tiles transcoded at the send (registered, DEFERRED).
- 2026-10-21 (night) — THE BUILDERS A FIFTH CHEAPER, THE SAME BYTES (NOT committed). (1) A CHUNK'S CLEAR-AIR AND BEDROCK
LAYERS FILLED BY THE CHUNK'S OWN SKIP RULE, ONE LAYER AT A TIME (`vd_terrain::chunk::cell_pass`): a chunk the surface
crosses evaluated every cell of its 62 layers; a layer whose corners stand more than a cell over every surface of the
column, or under every surface less every reach, is now filled with the bytes the cell pass writes there (the rule
`generate_in` applies to a whole chunk). (2) THE BOX A ROW AT A TIME (`vd_terrain::lattice::sample_box_in`): each core
row copied whole from the chunk, the halo's layers filled by the same rule over the box's own columns, and the halo's
cavern lattices built only when a halo cell first reads one (`BoxColumns`; the old prologue kept for its test).
(3) THE FREE PARENTS FIRST (`vd_client::chunks::ParentCache::get_free`): a build takes or builds every parent no other
worker is building, and only then waits on the ones in flight (waits 3 900 → 1 470 a bench round). CHECKED: the chunk
bench's hash of every one of the stand's 13 269 pieces the same, the generator's golden pins (chunks and meshes) green.
MEASURED: 5.51 → 4.36 ms of thread CPU a piece, 826 → 1 087 pieces a second on five builders; THE LOGIN AT THE STAND
(the new server binaries both ways, two each) 60.8 / 56.5 s → 50.4 / 48.4 s, a build's mean 11–12 → 8.4–8.9 ms, the
picture the same (one level on 0.02 % of the pixels). TRIED AND REFUTED, REVERTED: the column passes keyed by the tiles a
column reads instead of the cache's epoch — a login's passes kept and run the same (~14 500 and ~16 800) either way, the
slices of a column are built before the next tile lands; a larger column cache (4 096 against 128) saves 1 % on the
bench. The login's completion line now names the column passes kept and run and the parent meshes' counts.
- 2026-10-22 — THE PLAYER'S DISK CACHE BUILT (ruling B86 item 7; NOT committed), READ BY NEED. `vd_bins::disk_cache`
stands beside the client's transport (the core untouched): every artifact part and every fine record the gateway relays is
kept on disk, one directory per artifact named by its digest and the two fine levels' input words (a new world version or
fine version reads none of the old), each file written whole and renamed. A head the disk holds is followed by that
artifact's own parts; the FINE records are read BY NEED: the renderer states each body's drawn and lead eye
(`vd_client::artifact_book::FineEye`, written by `sync_terrain`), the cache names their tiles by the one call
(`fine_needs_of_head` — a test: the lane's banded body names the gateway's tiles) and reads the records that bring each
tile to its level, coarse first, 1 MiB a step, holding back a tile whose wire record is on its way (a disk record between
a wire record's parts would start the receiver's assembly over). The gateway counts a 128 m tile the client states as
served. A FIRST BUILD read everything at the head: one 2.9 s step of the network thread, and every tile ever kept for a
body seen far away — REFUTED by its own measurement and replaced. MEASURED at the walker's stand (the cluster restarted
each login): cold 50.5 s; warm 40.3 / 40.4 s at 2 MiB a step (24–27 slow steps of the network thread), 40.3 / 38.3 s at
1 MiB (3–5 slow steps); 17 075–17 115 builds against 20 902 cold; the disk caught up within ~5 s; the pictures the same
(warm against cold: none past 2 levels, 0.03 %). With it: THE DECODER A WORD AT A TIME (`fine::coder::decode`: each
sample's ones and low bits from one 64-bit word; the Rice parameter from two bit lengths — the bit-at-a-time decoder kept
in the tests as the reference, equal on four rasters whole and cut short at every length; the receiver's fine decode
1133 → 914 ms over the login's 96 MB); A RECORD THE BOOK HOLDS IS NOT DECODED (`accept_fine`: a duplicate, the wire's
16 m records after the disk's); THE FINE BOOK CHANGED IN PLACE (`hold_fine`: `Arc::make_mut`, a copy only while a reader
shares it — a copy per tile grew with every tile a flight holds). FOUND: in the headless capture the HARVEST'S CAP binds
(48 pieces a frame at the capture's ~70 ms frame ≈ 670 a second, the login's 460–720) — the window's frame lifts it
(2 880 a second at 60 fps), so the capture's login times understate the builders; A/B comparisons stand. A RED TEST ON THE
COMMITTED TREE registered (DEFERRED: `fine::tile`'s water round trip against B116's `level_where_full`). Tests: the cache's
four, the gateway's held tile, the receiver's first book and in-place book, the lane's needs, the coder's equality.
- 2026-10-22 — THE GPU FRAME READ BY THE GPU ITSELF, AND THE SKY LIGHT'S MAP HALVED (the speed work; NOT committed). A
smaller vertex REFUTED first: an unread 16-byte attribute on every ground vertex (32 → 48 bytes, 2.64 → 3.58 GB held) left
the GPU frame at 69.4 ms and the main pass at 33–35 ms (two runs each), so the vertex bytes are not the cost. THEN A METAL
SYSTEM TRACE of the settled client at the walker's stand (`xctrace`, 4 s, 55 frames; headless 1284 × 720): the main
pass's VERTEX stage 27 ms a frame and its fragment stage 15; and the engine's sky-light probe (`AtmosphereEnvironmentMapLight`
→ `GeneratedEnvironmentMapLight`, filtered EVERY FRAME: the radiance mips by importance sampling, the irradiance by 1 024
samples a texel from the cube's full-size level) ~20 ms a frame of compute that overlaps the rendering only a quarter of
its time — a cost the per-pass clock never showed. BUILT: the map's edge 256 a face (`sky::ENV_MAP_PX`; the engine's
default 512; `VD_SKY_ENV_PX` stays the knob). MEASURED (`VD_GPU_CLOCK=passes`): the GPU frame 68.2 ms at 512, 57.3 / 56.8 ms
at 256 (the knob, then the default), 51.7 ms at 128; the picture against 512 none past one level (1.8 % of the pixels by
one at 256, 3.6 % at 128: the 8-bit rounding). 128 NOT taken: the stand holds no water, and the sea reads the map through
its GGX lobe; the water's reflection at 256 is reasoned (a lobe many texels wide at either size, a cloudless sky), not
pictured. The vertex stage stays the frame's largest part: the tier rule's vertices (DEFERRED, the owner's call).
- 2026-10-22 — THE SPEED WORK COMMITTED (342bad8, branch `perf`, the owner: "Commit and continue with optimisations. Compare
pictures and show them to me, then we will make a decision"); THEN THE SKY LIGHT DRAWN WHEN ITS INPUTS MOVE, AND THE
DETAIL RULE PRICED IN PICTURES (NOT committed). FOUND: the engine drew and filtered the sky-light map in EVERY 3D view (the
headless capture's probe camera filtered it a second time before the frame's cube was drawn — capture frames only; the
window has one camera), and one drawing and filtering costs ~5.5 ms of the GPU frame at 256 a face (every 4th frame:
54.0 → 49.9 ms). BUILT: the vendored ninth change (`EnvironmentMapRefresh { redo }`; a view's own map filtered in that
view alone) and `sky::judge_sky_light` (DEFERRED's sky-light entry, 🟩): the map is drawn again when the body's air
changed or an input moved past a tolerance from the body's own air (the height ~2.4 m, the turn ~9 µrad on the home
planet), or every 30 frames. MEASURED (headless): the walker's stand 54.0 → 49.6 ms, the picture the same (max 1 level);
the window's path (the reconstruction at 0.67) 58.8 → 53.7 ms, its pictures within the path's own run-to-run noise (0.33
% of the pixels past 8 levels against a same-build control's 0.51 %). Tests: `vd-client-render` sky 2 of 2 (the
tolerance from Earth's air; the judge at each input's edge); clippy clean. THE SEA STAND (account 1000 at the window
stand of generator 26, 317 m over open sea, the star 15° up; its tiles solved at the first login, 501 s): the sky map at
512 / 256 / 128 and the judge — every pair differs by the waves' own motion (a same-build control 2.1 % of the pixels
past 8 levels; 512 2.7 %, 128 1.9 %, the judge 2.0 %), the sea's mean colour by under 0.15 of a level: the map's size
does not show on the water. FOUND THERE: the main pass 50–55 ms over the sea against 29 ms over the mountains with
fewer vertices (41 M against 59 M) — the waves' per-pixel sum (`ladder_fade.wgsl` `sea_waves`), the next target.
READINGS (temporary builds, not kept): a bare vertex stage 29.2 → 25.0 ms (the vertex arithmetic is ~4 ms); no far-edge
discard 54.0 → 50.6 ms in the capture and 58.8 → 57.4 ms on the window's path, the finer rung then lying on the coarser
past its band (0.58 % of the pixels, up to 61 levels: two surfaces in one place shimmer) — refused. THE DETAIL RULE IN
PICTURES (the reference pixel ×1.25 / ×1.5 / ×2): 9 940 / 6 817 / 3 948 pieces against 15 258, 40.3 / 28.5 / 16.9 M
vertices, the GPU frame 46.7 / 39.8 / 32.4 ms against 54.0, the login 26 / 20 / 14 s against 36, 3.6 / 9.2 / 16.7 % of
the pixels past 8 levels; only the rungs under 16 m coarser (×2 / ×1.5): 48.2 / 49.6 ms, 3.2 / 2.6 % — a worse trade than
×1.25 everywhere. The pairs, the wipes and the owner's questions: the artifact "Terrain Speed Choices"
(https://claude.ai/artifact/LTQ9YuVBxQPRRks1FpCAWa). THEN THE SEA'S WAVES AT HALF THE COST (NOT committed): every sea
pixel sums up to 10 bands × 48 directions (`sea_waves`), four memory reads a direction; the profile's wrap is now a mask
(1 024 samples, a power of two: the same index), the projection onto the sea's plane is taken once a pixel (linear: the
same sum), and the wave block holds ONE ROW A DIRECTION (the turned direction times the root of its share, the eye's place
along it; the weight is the row's length) and A SAMPLE WITH ITS STEP to the next (`vd_client::waves::BLOCK_ROWS`: 1 + 20 +
480 + 5 120 rows). MEASURED at the sea stand: the main pass 50.7 → 35.8 (the mask and the projection) → 33.2 ms (the
packed rows), 18.8 ms with the waves off; the GPU frame 63.1 → 45.7 ms; the picture against the old sum within float
rounding (the closest pair of runs max 3 levels on 0.13 % of the pixels — the waves move with the clock between runs; the
mask and projection alone max 1 level); the walker's stand unchanged (max 1 level). Tests: `vd-client` waves 5 of 5;
clippy clean on `vd-client` and `vd-client-render`. THE OWNER: *"All optimisations looks ok for me. Please check if we have
degradation yourself"*. THE CHECK (headless, each pair against a same-build control): (1) END TO END, the session's first
client and servers (`e618627`) against today's (342bad8 + the sky judge + the waves): the mountain stand max 1 level (1.7 %
of the pixels by one: the sky map 512 → 256), the same pieces, the GPU frame 70.6 → 48.9 ms; the window's path (the
reconstruction at 0.67) 0.31 % of the pixels past 8 levels against the control's own 0.54 % (the reconstruction's history),
54.2 against 72.7 ms; the sea stand 2.3 % past 8 levels against the control's 2.7 % (the waves' motion), the sea's mean
colour 0.1 of a level (the sky map), 46.5 against 82.6 ms. (2) THE SKY JUDGE UNDER A TURN: a 1.2 rad look and the picture
0.6 s later, the judge against a map drawn every frame: max 1 level — the map is drawn in the world's axes, so the camera's
turn is no input (at the capture's ~14 frames a second the sun's own motion redrew it on 221 of 1 200 frames); the sun's
COLOUR joined the judge's inputs (a third test edge). (3) VERDICTS: the detail rule ×1.25 NOT TAKEN — at 3× with hard
pixels the near slopes' thin gully streaks fade and the crests soften (×1.5 loses them and shows a few bright specks far
off): a quality loss; the sky map at 128 NOT TAKEN — no change on land or on this sea, but a calmer sea's sharper
reflection is not pictured, and with the judge it would save ~2.7 ms only on the frames that redraw (fast flight). OWED:
a fast climb and a sunset flown in the window with the judge (B27's pop detector); a flight at speed for the fine tiles'
tighter ask (no hull in this slot).
- 2026-10-22 — FAST FLIGHTS, AND THE GROUND THAT ROSE AFTER IT LANDED (NOT committed; the owner: *"Please do all checks on
the super fast speed flights. Before without speed optimisations we had loading artifacts as white spaces. Also, different
rungs for some reason were on different height, so when loading, it felt like a wave - rung was going up a bit after the
load"*). THE INSTRUMENT: `examples/fast_flight.rs` — `plant` (cluster down) berths a test hull (seq 7, 2 000 m/s², parked
level) 40 m from the walker's stand in slot 8's store; `fly` boards it by the moving-eye gate's own walk (`cross_leg_at`,
parked until the crossing commits — the library's `board_hull` creeps through a hull before the crossing commits), looks
along the nose, pushes to a speed and coasts, reading the stamp every 100 ms and recording four consecutive frames every
2 s; `read` counts the probe's holes (no ground under ground in a column) — and the client logs THE LANDINGS once a second
(rose from sunk ground / from ground at its own height / over no drawn ground / rough upgrades). Headless 1284 × 720 on
THIS machine: an Apple M4 of 10 cores, so 5 terrain workers (the owner's M4 Pro: 7). THE FLIGHTS (2–4 km up at 1 and 3
km/s, 3–8 km at 10, 3–24 km at 20; all over solved ground, no rough piece), the session's first build against today's:
builds 134 / 135 / 119 / 125 against 348 / 393 / 326 / 322 a second; holes at most 37 px in a frame on either; the
finest rungs at speed drop by the bounded ask (F9) on both (at 2 km/s no rung-2 piece and 734 rung-3 pieces drawn against
2 036 and 3 330 at rest). ★ FOUND, THE WAVE: a coarser chunk inside the finer ring's reach is drawn SUNK by its rung's
sink wherever the finer chunk is late (16 m at rung 3, 40 m at rung 4, 54 m at rung 5, 121 m at rung 6, 272 m at rung 7;
`examples/ring_sink`), and the finer chunk then rose out of that sunk ground over the ramp — 290 / 335 / 279 / 256 such
rises a second at 1 / 3 / 10 / 20 km/s; the own-height stand-in of 2026-09-30 covered only the login's stand-ins, and the
owner's word then: "this is not an option during flight". TRIED AND REFUSED: a WHOLE chunk turned into an own-height
stand-in while any finer chunk under it was missing — the coarser ground poked through the finer chunks that HAD landed
beside the missing one (a speckle at every ring's edge in the probe's rung map; the pixels crossing a rung between frames
626 k → 1.43 M; it first thrashed: `parent_keys` names the halo's neighbours too, under which nothing is missing). ★ BUILT,
THE OPEN QUARTERS (the ring-sink law "a rung is drawn at its own radius wherever nothing covers it", at a quarter's
grain): the chunk's tag carries four bits (`vd_client::arrival::QUARTERS_SHIFT`; the clock now 24 bits, wrapping every
4.5 h; `motion::previous_age` reads 24 bits signed), one per quarter of its footprint — the finer column over it; every
vertex carries its quarter (`chunks::vertex_quarter`, `ATTRIBUTE_QUARTER`, the sea sheet's from its ground's); the three
ground shaders hold a vertex over an OPEN quarter at its own height (`sink_weight_at`); each frame after the harvest the
wanted chunks still building open their parent column's quarters (`terrain::open_quarters`), so a chunk that lands this
frame closes its quarter in the frame it appears in; a chunk landing over an open quarter, and an orphan (no next-rung
chunk drawn under it), starts on its coarser surface itself. MEASURED (the same flights): rises out of sunk ground 0 / 0 /
0.2 / 1.7 a second (rises from ground at its own height 295 / 372 / 303 / 204); the rung maps clean (no speckle); the
pixels crossing a rung between frames as without the cure (636 k against 626 k at 1 km/s); the pop detector's count past
its floor scattered as before (per recording 1–723 on both builds; medians 45 → 67 at 10 km/s, 58 → 21 at 20 km/s).
Tests: `vd-client` arrival, motion and chunks 73 of 73 (the quarters' tag and weights, the 24-bit clock); clippy clean
on `vd-client` and `vd-client-render`. NOT YET: the window's own look in flight; flights over ground no shard has solved.
- 2026-10-22 — THE FAST-SPEED STEP, PART THREE: THE DESCENT AND THE BUILD, THE SAME BYTES (NOT committed; the owner: "Let's
make the fast speed optimisations … the amazing quality and far view is a requirement"). MEASURED FIRST, in the client in
flight (1 km/s, 5 builders on this 4-performance-core M4): the home planet's descent ran 118 ms a time (5.6 a second, most of
one builder: its inside-horizon pass 18 ms, the far pass 6, the draw's occlusion 71, the emission 23 — every phase 3–6 times
the quiet bench's, so the machine's contention and not the work), the far planets' descents 0.1 ms; a piece built in
12.4 ms against 7.5 ms with two builders (the five share four fast cores with the frame). The builders stood ~97 % busy;
nothing was built and thrown away (the new landing log's `dropped` and `discarded` ~0). THE DESCENT (`ladder_view`,
`skyline`; `examples/chunk_bench --fly N S --lead M --shadow TAN`, its wanted sets hashed): (1) the drawn eye's occlusion
walk judges only the lead eye's hidden columns, and runs at all only when the lead eye hid something and the eyes differ;
(2) the first walk reads the column geometry the descent already read; (3) the casting set answers once a caster column;
(4) the set's trees are built whole from sorted runs (a key met twice takes the key-by-key path); (5) a wall is held as its
elevation's tangent (no `atan2` a ray), its azimuth span takes one `atan2` a corner, a ray already over the wall's highest
is not worked; (6) ★ A WALL IS RAISED ON THE RAYS ONLY WHEN A COLUMN NEEDS IT — a column over every stated wall's highest
clears with no ray read. The flight's descent at the walker's height with a lead 29.6 → 10.4 ms on the bench; the four
flights' wanted sets (hidden and casting sets included) hash as before. THE BUILD, every piece of the walker's stand
(13 269) and of a stand 52 m over the hills (16 682) hashing as before: the cave tubes pay no distance outside a carver's
box (70 % of the distances at the stand), the box's cavern lattice serves the chunk's own cells (it holds every node the
chunk's does), each vertex's rung-0 cell is found once for its two water reads, and ★ A DRAWN PIECE LEAVES ITS PARENT MESH
for the finer pieces that read it (`ParentCache::deposit`, the descent's `parent_slices` stated to the cache): the stand's
parent builds 7 720 → 6 450, the login's in the client 8 696 → 7 343. Bench: −3 to −5 % a piece (one fast core, an even
sample: 10.04 → 9.59 ms). FOUND ON THE WAY: the deposit written into `geometry_from`'s own body cost every piece a sixth
(code generation); it lives in its own uninlined function. THE CLIENT'S FLIGHTS against the committed client (builds a
second, urgent gap, frames a second; this machine's runs scatter about ±15 %): 1 km/s 405 → 401 / 2 168 → 2 203 / 12.8 →
15.5; 3 km/s 453 → 461 / 3 677 → 3 657 / 14.7 → 13.7; 10 km/s 374 → 401 / 2 516 → 2 390 / 17.9 → 24.1; 20 km/s 322 → 380 /
1 411 → 1 168 / 26.4 → 21.1; holes ≤ 13 px a frame against ≤ 23. The cheaper descent ran more often (5.6 → 9 a second),
so at 1–3 km/s the builders gained little; its cadence is the interpolation buffer already. Still pictures at the stand
the committed client's (3 pixels a level apart). Tests: `vd-client` 428, `vd-client-render` 16, `vd-recipe` 73,
`vd-terrain` lattice/chunk/height 41; clippy clean. NOT YET: the window; the owner's machine (10 fast cores, 7 builders),
where the contention measured here should be far smaller.
- 2026-10-22 — THE FAST-SPEED STEP, PART FOUR: THE FRAME'S OWN WORK (committed with the detail map; the owner: "Commit and
continue please"). MEASURED with a client built with symbols (`sample` in flight): in the capture the frame waits on the GPU and on
the capture's own read-back (the probe camera's second opaque pass, 11.9 ms of a 48 ms GPU frame, and the per-frame copy
exist only in the capture), so the window's own cost is read piece by piece: the terrain's main-path work (the frame's
named pieces, now with `harvest`, `quarters` and `waves`). AT REST it was 5.7 ms a frame with nothing moving — the release
walk over every held chunk 3.1 ms, the placement 2.2 ms (of which the sea's wave block 2.4 ms, rebuilt each frame) —
and in flight ~10 ms. CURED, each the same picture (the stand's still within a level on 23–40 pixels, the dither; the
rung map identical; the sky's light after a 1.2 rad turn against a map redrawn every frame within a level on 18 pixels):
(1) THE LANE COUNTS CHANGES BY REALM (`ChunkLane::changes_of`) and the release walk walks only a realm whose wanted set or
count moved (the far planets' rows move every frame, the still eye's ground not); (2) the release decided over the held
chunks themselves in one pass, and the wanted casters found from the casters' side; (3) THE PLACEMENT SKIPS A REALM whose
row and count are as last frame's (its numbers carried for the stamp); (4) THE WAVE BLOCK transforms the slope alone (the
height's transform was thrown away) with the turns from a table worked once (`waves::twiddles`, the same bits: a test);
(5) the descent states each key's priority beside it (`WantedSet::priorities`) and the request walk asks a key it found
absent without reading its residency again (`ChunkLane::request_absent`); (6) the sky map's generator prepares no bind
group on a frame that keeps the map (the vendored ninth change, PATCH.md); (7) the landing's stand-in census summed and
logged once a second (it was formatted every frame in flight). THE MAIN-PATH TERRAIN WORK: at rest 5.7 → ~1.2 ms a frame
(release 3.1 → 0.5, place 2.5 → 0.6 with the waves 2.4 → 0.45); in flight (1 km/s) ~10 → ~5.7 ms (request 3.5 → 2.3,
release 3.2 → 1.2, place 2.2 → 0.9). LEFT, MEASURED: the engine's own per-frame buffer writes (staging buffers for every
uniform and storage write, the new meshes' slabs, the dev overlay's egui) — an engine matter; the request walk still reads
every wanted key on a frame without a new descent. Tests: `vd-client` 429, `vd-client-render` 16; clippy clean.
- 2026-10-23 — THE DETAIL MAP (ruling B124; the owner: "All right, let's do shading with normal maps. Give me comparison when
done. Also measure performance on high speed flight"; committed with part four, the owner: "Commit all please"). The ground's shade moves out of its
vertices into a DETAIL MAP per drawn piece (`vd_client::detail`: the next finer rung's column normals and narrow-river share, two to a cell,
and the piece's own — each column's surface point and its four neighbours' through `vd_terrain::chunk::column_patch`, the
column rule the chunks read, without the biome and the province: `vd_recipe::plan::column_height_at`, `ColumnRead::surface`;
`vd_client_render::detail`: an atlas of two `Rgba8Unorm` texture arrays, 96 pages of 64 slots, a slot leased per landing
piece and freed with its entity, written in the render world's prepare stage; the shader blends the two levels across the
fade-out band as it blends the shape and reads the rock by the slope's law per pixel), and the drawn geometry steps ONE
RUNG COARSER (`DETAIL_PIXELS` 2, `ladder_view::pixel_rad`; the tiles sent and the sun's shadow reach keep the reference pixel,
`reference_pixel_rad`, `reference_switch_m`). EXACT: under the old rule every one of 13 269 pieces' triangles is the same
(`chunk_bench --soup`). MEASURED (headless, this M4, back to back with today's client): the walker's stand 15 258 → 3 960
pieces, 59.0 → 16.9 M vertices, the GPU frame 48.3 → 29.5 ms (main pass 24.9 → 13.6), login 38.3 → 22.2 s; the window's
path (0.67) 53.1 → 32.6 ms, login 40.3 → 22.2 s; the sea stand 45.9 → 32.6 ms, login 34.3 → 24.2 s; 53 m over the ground
25.5 → 25.0 ms, login 50.4 → 28.2 s. The builders: 3 315 pieces at 8.2 ms of thread CPU (the map ~3.9 of it) against 13 269 at
4.1 ms on the bench — half the work. PICTURES: 7.6 % of the walker's stand's pixels moved by more than 8 levels (the coarser
geometry without the map 16.7 %; the map on today's geometry 3.9 %), on the crests' outlines; the window's path 6.1 %; the
sea 2.2 % (the waves move, two runs of one build 2.1–2.7 %); 53 m over the ground 4.3 % — today's picture there has light
leaking through the shadow ladder's coarse casters (today's client with every piece casting itself draws the new picture to
the level, 0 pixels over 4 levels). FAST FLIGHTS (1 / 3 / 10 / 20 km/s, `fly4.sh`, new against today): urgent pieces missing
4 / 311 / 477 / 323 against 2 161 / 3 738 / 2 380 / 1 294 (a new piece four times the ground); the capture's frames a
second 27.5 / 25.0 / 24.0 / 29.7 against 18.1 / 18.5 / 23.1 / 28.4; frames with a hole 0 / 0 / 5 / 12 (largest 7 px) against
0 / 8 / 4 / 5; the widest pop 14 / 93 / 21 / 23 px against 75 / 104 / 108 / 72; pieces built a second 251 / 275 / 255 / 196
against 361 / 413 / 386 / 375. Tests: `vd-client` (the detail map's six, the ladder's nine re-read for the coarser rule),
`vd-client-render` 19, `vd-terrain` chunk 15, `vd-recipe` 73; clippy clean.
- 2026-10-23 — THE FAST-SPEED STEP, PART FIVE: THE MAP'S PRICE AND THE RECONSTRUCTION'S READS (NOT committed; the owner:
"Proceed"). MEASURED first: the window's path's 5.4 ms "shadow" pass is the depth and motion PREPASS (the shadow pass 0.7 ms:
with no caster the prepass reads 4.8 ms and the shadow 0.7; at full scale the reconstruction halves with the display's
pixels, 4.36 → 2.04 ms), so the window's frame is the ground's vertices twice (prepass and main pass) plus the reconstruction
and the sky; casters that build a map they never draw are two at the walker's stand. THE BUILDERS (the profile of the map:
86 % reading columns — the integer root of each column's direction, a roughness noise and a bench no fine column uses, the
fine tiles' sixteen-sample curve and the shore's five samples read column by column), each the same bytes: (1) the map's
point is the FLOAT ROOT of the column's axis sum (`vd_recipe::plan::site_axes`, `vd_terrain::chunk::surface_point_m`), and
a height with no octave over it works out no direction (`column_height_of_axes`); (2) NO OCTAVE, NO ROUGHNESS NOISE
(`relief_parts_from`) and NO STRENGTH, NO BENCH (`terrace`) — both nought by their own arithmetic; (3) the bends once a row
and a column of a patch (`face_bend`, `axes_of_bends`); (4) THE FINE GROUND AND THE SHORE'S WATER READ AS BLOCKS
(`FineBook::z_block`, `FineBook::shore_water_block`, `ZField::fine_z_block` / `fine_water_block`, `ColumnRead::fine_block`):
each sample read once and each Catmull-Rom row sum once for the columns that share it (`catmull_rom_4`, `catmull_rom_16`'s
own sums in its own order), for the map AND the chunk's own column pass; a block that crosses a face or a missing tile reads
column by column. EXACT: the 3 315 pieces of the walker's stand hash as the committed client's (`chunk_bench --soup`), the
terrain and mesh pins green; of the maps' 44 million texels 1 277 move by one level (the float root at a rounding edge). The
bench: a piece 8.2 → 4.5 ms of thread CPU, 597 → 1 075 pieces a second on 5 workers; in the client a piece 16.1 → 10.6 ms.
THE RECONSTRUCTION: its compute pass works each render pixel's tone, sky share, the nearest surface of its 3 × 3 with its
motion and the 3 × 3's reactive value ONCE (a 10 × 10 tile in workgroup memory), and the display pass reads them — 4.35 →
4.06 ms (two runs of each), the display picture as the committed client's within two runs' noise (0.34 % against 0.29 % of
the pixels past 8 levels). STILLS (headless, against the committed client): the walker's stand login 22.2 → 20.2 s, GPU
29.5 → 29.3 ms, 93 pixels past 8 levels (single specks on the sharpest sunlit edges, the same at 6×); the window's path login
22.2 → 18.1 s, GPU 32.7 → 31.0 ms. ★ A B124 DEFECT FOUND BY THE FLIGHTS (the committed code): the detail map made a ROUGH
piece (built before its own fine tiles landed) wait for its finer pieces' tiles too (`ChunkLane::upgradable`), and those may
stand past the fine ground's reach, whose tiles are never asked for — with the faster builders 5–7 pieces at the flights'
stand were built rough and stayed rough for good, so "the ground in view is complete" never came (in the window: the login's
loading screen that never goes). CURED: a rough piece waits for its own and its parents' tiles alone; built again, a piece
whose map still starts on a coarser ground is a COARSE piece and waits for the finer tiles there, never holding the screen.
THE FLIGHTS (`fly4.sh`, new against the committed client's B124 runs): urgent pieces missing 5 / 294 / 512 / 284 against
4 / 311 / 477 / 323 at 1 / 3 / 10 / 20 km/s, pieces built a second 254 / 287 / 279 / 269 against 251 / 275 / 255 / 196 —
barely moved, because THE FLIGHT HERE MEASURES THE MACHINE, NOT THE BUILDERS: in the 10 km/s coast the CPU stood 0 % idle,
the local cluster's three shards took ~4.8 cores (the home planet solving new 128 m tiles under the path, 34 s a tile, 81
waiting), other programs ~2, the client ~2 — its queue never emptied (1 100–1 600 pending). THE BUILDERS ALONE on the same
path (`chunk_bench --sim-flight V 8`, the recorded login, 5 builders, the committed bench against the new): urgent missing
0 / 78 / 778 / 1 078 → 0 / 0 / 348 / 827 at 1 / 3 / 10 / 20 km/s, pieces a second 239 / 464 / 434 / 369 → 238 / 614 / 878 /
700. So the builders keep up to 3 km/s now and halve the gap at 10 km/s; in the game the shard is not on the player's
machine, and the owner's M4 Pro has 10 fast cores to this M4's 4.
THE ORBIT STAND (B124's owed check; 2 000 km over the walker's stand, the nose 45° down): the map's eight-bit normals
against the vertices' exact ones on the same geometry, 69 pixels past 8 levels (0.010 %), the limb none; the new client
against the one before B124, 0.40 % — B124's coarser rung loses small water from orbit (a 12 × 6 pixel bay gone, the
fjords blunter); registered in DEFERRED for the owner's call. GPU at orbit 20.0 → 18.3 ms, 1 473 → 359 pieces.
- 2026-10-23 — THE FAR RUNGS AT THE REFERENCE PIXEL, PRICED (NOT committed; the owner: "can you do the measurements?
Ideally the far view has same details as closed ones, but of course with way lower resolution"). A measurement switch
(`VD_DETAIL_FAR_RUNG`, `ladder_view::pixel_rad_at`, the switch, the tier rule and the T7 floor read the rung's own pixel):
the reference pixel from a cut rung up, the detail rule under it. One batch, three stands (the window's path at the
walker's stand, 200 km up the nose 45° down, the orbit stand), pieces / vertices / GPU ms / login s:
today 3 960 / 16.9 M / 32.2 / 24.2, 1 664 / 7.0 M / 26.1, 359 / 1.4 M / 21.2; from 890 km (rung 11) 3 931 / 16.8 M / 30.8 /
24.2, 2 583 / 9.5 M / 26.0, 1 485 / 4.3 M / 19.8; from 222 km (rung 9) 4 705 / 21.0 M / 34.0 / 38.3, 5 120 / 22.1 M / 30.4;
from 56 km (rung 7) 6 495 / 29.8 M / 39.8 / 50.5, 5 669 / 24.6 M / 32.2; everywhere 15 258 / 59.0 M / 55.0 / 88.8. The ground
stand's pictures against today's: 0.55 / 0.36 / 0.96 / 7.8 % past 8 levels against two runs' 0.56 % — THE FAR RINGS (the
ranges over the horizon, 55–445 km) hold half the ground's pieces and show nothing more at the reference pixel (the map
carries their shade; the claim that most vertices stand near the viewer was WRONG). 200 km over land: the 890 km cut is
today's picture to the pixel, the others within a few per cent (the map again). FROM ORBIT every cut gives the coast of
the client before B124 (0.09 % against today's 0.47 %, the 12 × 6 px bay back) and more relief than either (the maps carry
rung 11's normals). FOUND: the orbit at the reference pixel draws rung 12, the coarsest rung that reads the 128 m tiles,
over the whole visible disc (~19 500 tile reasons; the shard here ~1 a second): 845 pieces stay rough, the view never
completes — as before B124; today's rule escapes only at orbit (rungs 13+ read the 8 km rows), at 200 km it does not
(243 rough). The owner's call; recommended the reference pixel from 890 km with the advance calculation (B86 item 6) or a
loading screen that does not wait on the far rows' pieces. ★ RULED B125 (the owner: "Yes, go with full resolution
please") and BUILT: `vd_client::detail::FULL_PIXEL_RUNG` 11, `ladder_view::pixel_rad_at` (the switch gone); a far eye's
counts and the orbit's rungs are the ones before B124 again (1 015 / 425 / 214 / 120 / 61 / 27 / 6 chunks at 1.5–34 radii,
the orbit 11–14), the new test reads the tier rule on both sides of the cut. Tests: `vd-client` 437, `vd-client-render`
19; clippy clean on both.
- 2026-10-23 — THE FAST-SPEED STEP, PART SIX: THE GAP'S PLACE AND THE FULL SCREEN (NOT committed; the owner: "Commit and
proceed", after part five and B125 were committed as f016940). NOTE: this M4 was shared all day with other programs (two
Codex services ~92 % each, Chrome ~160 %: about 3.5 of its 4 fast cores), so the builders ran on the efficiency cores (a
piece 8.5 ms of thread CPU against part five's 4.5); every number below is a back-to-back pair. (1) THE GAP'S PLACE
(`chunk_bench --sim-flight` now reports by rung: the urgent pieces missing and wanted, the builds, their milliseconds, the
builds no longer wanted when done): at 10 / 20 km/s the whole gap is the finest urgent rungs (3–4; 3–5 at 20 km/s), every
rung from 6 out is built in time, no build is wasted; the client's bounded ask (F9) pulls exactly those rungs in. (2) THE
BUILD HAS NO HOT SPOT LEFT: the detail map 16 %, the parent meshes 16 % (0.64 parent builds a piece at the stand, 0.8 in
flight — the morph's four columns × two slices, mostly never drawn: the geometry, not a waste), the column pass 14 %, the
cells 16 %, the extraction 10 %, and per vertex the ray against the parent 10 %, its placing 8 %, the packed normal 6 %.
TRIED AND REFUSED: a footprint pass before the parent's ray test (every triangle whose face-axis footprint stands clear of
the vertex skipped) — exact once the finer vertex is read through the face parameter (`n >> rung` does not halve where the
edge's cell count is odd, so two rungs drift apart by up to half a coarser cell toward the face's far edge), but MEASURED
SLOWER (8.0 against 7.7 ms a piece): a vertex meets only 2.2 cells × 4.1 triangles, and the pass let 45 % through.
FOUND: at 200 km up, with five builders, two or three pieces over unsolved ground differ from run to run (which parent mesh
a piece reads first); with one builder every piece is the same — registered. (3) THE FULL SCREEN, MEASURED FOR THE FIRST
TIME (`VD_CAPTURE_GRID=<w>x<h>`, a measurement override of the capture's render grid; the detail rules keep the reference
pixel, as the window's do at any size): the window's path at 2140 × 1200 render pixels, 3194 × 1791 display (5.7 M, a
MacBook's full Retina screen), GPU frame 47.5 against 30.4 ms at the capture's own size; the per-pixel passes grow 2.7×:
THE RECONSTRUCTION 11.0 ms (4.0), the main pass 9.8 (8.0), the prepass ~6 (~5), THE SKY 5.7 (2.1). THE RECONSTRUCTION'S
DISPLAY PASS was 8.7 of its 11 ms (MEASURED by leaving it out; its compute half 1.6) — and neither its sines (FSR 2.2's
polynomial Lanczos: −0.4 ms) nor its samples' width (16 bits: −0.4) was the cost: ITS REGISTERS WERE. CURED: the motion,
the depth test and the reactive value read first, then ONE pass over the 3 × 3 with every sum in the samples' order and no
array held (`reconstruction.wgsl`): 11.0–11.3 → 5.8 ms at the full screen, 4.0 → 2.15 ms at the capture's size; the picture
within two runs' noise at both (0.09 % against 0.10 %, 0.51–0.53 % against 0.56 % past 8 levels); the window's own frame at
the full screen 38.5–40.5 → 34.9 ms on this M4 (the capture's probe pass left out). Cleared targets instead of loaded ones:
nothing. THE SKY'S PRICE, for the owner (the march's steps, 16 today): 12 steps 5.95 → 4.33 ms, 4.2 % of the pixels 2–4
levels (the sky a little darker); 8 steps 2.96 ms, the sky 5–7 levels darker over its whole top, the hazed ground ~1 level
— so the ground's march could take fewer steps than the sky's (a vendored change, not built). Tests: `vd-client` chunks 58
(the footprint pass's equality test went with it), `vd-client-render` 19; clippy clean on `vd-client-render` and the bench.
★ RULED B126 (the owner on the sky's pictures: "I don't see the difference, so keep most performant"): THE AIR IS MARCHED IN
EIGHT STEPS (`sky::SKY_MARCH_STEPS`; the sky pass and the air's once-a-pixel march alike). Checked in the built client: the full screen's
window frame 34.9 → 31.4 ms (the sky 2.96 ms); the walker's stand (the capture's own multisampled path, the air's
once-a-pixel march) the sky 4.5 → 2.75 ms, 0.05 % of its pixels past 2 levels (little sky in that view). (4) THE FAR EDGE'S
DISCARD, PRICED (measurement only, the ground drawn opaque with no discard — a wrong picture past each band's edge, an upper
bound): the main pass 10.1 → 8.8 ms and the prepass with the shadows 6.6 → 5.8 at the full screen, the main pass 13.4 →
11.2 at the walker's stand — a discard keeps a tiled GPU from dropping the hidden layers of ground before it shades them.
Two ways to keep the edge without it are registered (the hardware's clip distance, `wgpu::Features::CLIP_DISTANCES`; or a
rung's pieces drawn opaque where they stand wholly inside their band's far edge).
- 2026-10-23 — THE FAST-SPEED STEP, PART SEVEN: THE FAR EDGE AND THE VERTICES, PRICED (nothing kept but a bench census; the
owner: "Yes, please try to do optimisations, make sure that there is no visual degradation, including on the speed fly").
(1) THE FAR EDGE AS A CLIP DISTANCE, BUILT AND WITHDRAWN: both ground stages ending the rung by the hardware's clip distance
(no discard, the material opaque) — but `wgpu` 27's Metal backend does not offer `Features::CLIP_DISTANCES` (only its
Vulkan backend sets it), so on every Apple GPU the path never ran (the on and off runs the same, 13.4 ms the walker's main
pass): withdrawn rather than shipped untested on other GPUs. (2) THE MAIN PASS WITHOUT ITS DEPTH WRITE after a depth prepass
(every ground fragment stands in the prepass, so a passing fragment writes back the value it was tested against): no gain
(9.7 against 9.6 ms at the full screen, 7.8 against 8.0 at the capture's size) — on a tiled Apple GPU the discard itself,
not the write, keeps hidden ground from being rejected before it is shaded; withdrawn. The remaining cure (a piece wholly
inside its band's far edge drawn with an opaque twin of its material) swaps materials in flight, and a swap onto a pipeline
not yet compiled leaves the piece undrawn for frames — a hole in a fast flight; not built. (3) THE PREPASS'S SECOND MORPH
(last frame's place for the motion) costs ~0.2 ms at the full screen (measured with the place carried by the realm's step
alone, a measurement): the prepass's 6.5 ms is its vertices. (4) THE GROUND'S FLATNESS (`chunk_bench --flat-census`, every
inner vertex's height over the plane of its ring, in cells of its rung, the walker's stand, 13.9 M vertices): 26.7 / 45.4 /
68.1 / 84.4 / 88.3 % stand within 1/64 / 1/32 / 1/16 / 1/8 / 1/4 of a cell (a cell spans two reference pixels at its
handover, so 1/8 of a cell is a quarter of a pixel) — the vertices a decimation of flat ground could drop under a
sub-pixel tolerance; the owner's call (its build cost per piece weighs on the fast flights). The window's own frame at the
capture's size now 20.5 ms on this M4 (the reconstruction 2.15, the sky 1.1).
- 2026-10-23 — THE FAST-SPEED STEP, PART EIGHT: THE FLAT GROUND THINNED AT THE BUILDERS' IDLE TIME (ruling B127; NOT
committed; the owner: "Build it, let's test it"). `vd_client::thin`: a half-edge collapse by the quadric error (Garland &
Heckbert 1997), each vertex carrying the area-weighted planes of the extracted triangles it absorbs; a fold only while the
neighbour's mean distance over them stands within a sixteenth of a cell and the folded vertex within that of the surface
the fold leaves — in its place and in its morph target — with no face turned over, no sliver, no change of topology; locked
(`chunks::thin_locks`): two cells of the piece's box on every axis, the sea sheet's vertices, the quarter lines; rung 0 not
thinned (no detail map); the unused vertices dropped. FIRST TRIED IN EVERY BUILD AND REFUSED: a re-fan by vertex removal
with an additive bound kept 98 % (the paint lock held 67 % of the vertices — a piece with a detail map paints from its map,
so the lock went); the quadric fold within the build cost 11–12 against 7.7 ms a piece (+45 %) — a fast flight's builders
cannot pay it. BUILT: THE FIRST BUILD IS THE PLAIN ONE, BYTE FOR BYTE (`chunk_bench --soup`: 3 286 of 3 286 the same), and
a resident piece is built again thinned at a class past every other (`THINNING_PRIORITY`, `THINNING_IN_FLIGHT` 16; MEASURED
at 4: ~35 pieces a second), landing whole in its place (`ChunkLane::unthinned`, `thinning`; `VD_TERRAIN_THIN=0` the
control) — and ONLY WHILE THE BUILDERS ARE IDLE (nothing else in their queue; a build for needed ground takes every waiting
thinning back, `withdraw_thinning`). MEASURED first without that gate: the flights paid it (1 km/s urgent pieces missing
233 against 159, the builders 153 against 165 a second, pops past the floor 889 against 805). THE BENCH: every piece of the walker's stand thinned, 13.88 → 7.24 M vertices (−48 %). THE CLIENT (headless, one
build, thinning on against off, 45 s after login): the walker's stand 16.83 → 10.29 M drawn vertices (with the skirts), the
window's own frame 21.5 → 16.7 ms (the main pass 14.1 → 9.8); the window's path 20.4 → 16.5 ms (main 8.0 → 5.8, prepass
5.6 → 3.9); the full screen 30.6 → 26.1 ms; over the sea 14.2 → 12.6 M vertices and no gain (its coasts and floor stay, its
waves' per-pixel shading carries the frame); 53 m over the ground 18.1 → 10.0 M and no gain (its near rungs' pixels carry
it); the login the same (52.6 against 50.6 s, the machine shared). After the login the stand's pieces are rethinned in ~30 s
(each once: a landing log showed no piece built twice). PICTURES against the control: the sea and the low stand 0 pixels
past 8 levels; the walker's stand 0.62 % (two runs of one build 0.02 %) and the window's path 0.71 % (0.56 %) — single
pixels on the sunlit ridges' edges, the edges moved under an eighth of a pixel; the shapes the same at 3× and 4×.
THE FLIGHTS WITH THE GATE (one build, thinning on against off, back to back; 1 / 3 / 10 / 20 km/s): urgent pieces missing
255 / 582 / 746 / 512 against 234 / 616 / 634 / 490; built a second 151 / 162 / 128 / 110 against 158 / 151 / 157 / 117;
frames with a hole 0 / 1 / 5 / 16 against 0 / 0 / 5 / 18 (widest 0 / 2 / 3 / 10 against 0 / 0 / 1 / 7 px); pops past the
floor 748 / 588 / 521 / 1 069 against 723 / 714 / 1 187 / 2 019; thinnings withdrawn 0.6 / 0.2 / 0 / 0 a second (at 10 and
20 km/s no thinning was ever queued) — all inside the control's own spread between two batches (urgent 159–234 at 1 km/s,
pops 765–2 019 at 20 km/s). At the walker's stand the gate leaves the rethinning whole: 16.85 → 10.29 M in ~30 s after the
login, then no build. Tests: `vd-client` 442 (the thinning's four, the lane's withdrawal and idle gate), clippy clean on
`vd-client`, `vd-client-render` and the bench.
- 2026-10-23 — THE FAST-SPEED STEP, PART NINE: THE SEA'S WAVES WALKED FOUR DIRECTIONS AT A TIME (no ruling needed: the
picture unchanged). PRICED first at the sea stand at the window's size (the main pass; the waves' clock held by the new
measurement switch `VD_WAVE_SECONDS`, since two captures on the moving clock differ in 44 % of the sea's pixels): today 21.0 ms;
a flat sea 11.3; the directions' loop taken out 12.4; one direction a band 13.3; eight 15.7; half of them 18.4–19.7; no
profile reads 18.6; the lighting with the smooth normal 21.2 (the light is not the cost) — 0.33 ms for each direction of
every band, far more than its few dozen operations: each direction's two reads (its row, then its profile) waited one after
the other. BUILT: each band's list row holds the direction over the period and the eye's place along it in periods (one dot
product and one sum a direction), the directions' weights four a row apart, and the shader walks `WALK` = 4 directions at
once, their reads in flight together (a padded direction adds nought). MEASURED back to back: the main pass 21.00 / 21.03 →
19.07 / 18.43 ms, the frame 31.5 / 31.9 → 29.4 / 28.5 ms; the pictures with the clock held: two runs of the old shader differ
in 46 pixels, the new against the old in 173 / 206 (0.03 %), none past 2 levels of 255. The unit test `the_walked_block_draws_
the_same_sea_as_the_packed_block`: the slope's error against the 64-bit sum 1.70e-5 against the packed block's 1.69e-5 rad.
Tests: `vd-client` waves 7 of 7; clippy clean on `vd-client` and `vd-client-render`.
- 2026-10-24 — THE WAVES' VERDICT AND RULING B128 (the owner: "I'm not happy how waves look today in general ... if this
shader do not allow to create realistically looking waves, we should use another one"). MEASURED (`water_bench windy`, the
year's sea wind the shard stores, 118 962 open-sea places every 0.5°): the wind 1.0 / 2.3 / 4.9 / 8.2 m/s at 5 % / median /
95 % / most (the sea stand 2.25 m/s; the home planet's g 9.82 m/s²); the windiest open sea 7.9 m/s at
`1018061.7,-488304.1,-6244063.0` (the sun 5.5° up at the capture's tick), a 6.4 m/s sea at `-405305.2,-2676202.1,-5739066.4`
(26.4° up). Pictures on the window's path at 5 / 30 / 300 m (the verdict page): the glint right for the wind; the water flat
(no height, round crests, no whitecaps); at the sea stand the drawing matches its Beaufort-2 sea. The law is the open oceans'
(an FFT evaluates the same plane-wave sum on a flat repeating square); THE OWNER: "Ok, proceed" — B128 (the height and
crests, the whitecaps, the light through crests; B107 stands). Found on the way: the Milky Way shows in a day sky (DEFERRED,
the stars in a day sky). Pose tool: the stand's sea point is `d × (radius + sea_m)`; the sea stand stands 81 m over the sea
(317 m over its floor).
- 2026-10-24 — SLICE S4, THE WHITECAPS (ruling B128; NOT committed). `vd_client::waves`: each profile sample carries a SECOND
CHANNEL, the convergence of the water's orbital motion (linear theory, `−Σ a k cos(k s + ψ)`), one sample a row (the slope and
the convergence, each with its step); each walk step's weights are followed by the convergence's (the roots of the shares
times each direction's part in the sea's plane at the eye); the band's second row carries the convergence's variance (the
profile's `Σ a² k² / 2` times `Σ share |d_t|²`). THE SHADER (`sea_waves` returns a `SeaSurface`): J = 1 + ∇·D summed under the
pixel's filter as the slope is; the share white = Φ((J_w − J)/σ_hidden) with J_w = 1 + σ Φ⁻¹(W), W = 3.84 × 10⁻⁶ U^3.41
(Monahan & O'Muircheartaigh 1980), the white diffusing at Koepke's (1984) effective reflectance 0.22 and the foam's roughness
one; far out the share is W itself (no step at any distance). FIRST BUILT WITH EVERY BAND: the white stood in pixel-sized
specks on the short waves (the 0.5–4 m bands carry as much of J's variance as the swell); NOW J sums the waves that BREAK,
the bands between the peak's wavenumber and 2.48² times it (Banner, Gemmrich & Farmer 2002 measured the breaking from f_p to
2.48 f_p), each by its share of that range. Tests: `the_whitecaps_share_is_the_winds_law` (10 m/s, 20 000 places: J's
variance within 3 % of the rows', the share under J_w 0.92 % against the law's 0.99 %), `the_block_draws_the_64_bit_sea` (the
normal within a milliradian, the convergence within a thousandth). The calm sea stand shows no white. THEN, ON THE PICTURES AND THE
TIMING: (1) the breaking waves' white stood as smooth OVAL DISCS ("pills"), a density on them only mottled them — NOW FRESH
FOAM: Whitlock, Bartlett & Gurganus (1982) measured fresh sea foam at 0.55, so Koepke's 0.22 is fresh foam on 0.4 of a
whitecap's area; the foam stands where the waves too short to break converge most (their J less its regression on the
breaking waves' J, so its share is 0.4 wherever the white stands; MEASURED first with the plain sum: a band across the
range's edge feeds both sums and the foam stood 13 % denser on the white). (2) THE COST: the whitecaps' sums cost the calm sea
stand's main pass about 2 ms (back to back, the machine shared: 18.6 / 19.7 / 18.9 → 22.0 / 21.3 / 20.8 ms; with the
profiles in half floats, two samples a row as before — `vd_client::waves::half_pair`, each value within a two-thousandth —
18.8 / 19.2 / 21.7 → 21.3 / 23.4 / 20.9: the profiles' size was not the cause). NOW THE ONSET: the coverage law is
Callaghan, de Leeuw, Cohen & O'Dowd (2008), measured with its onset (none to 3.70 m/s, 3.18 × 10⁻⁵ (U − 3.70)³ to 10.18 m/s,
then 4.82 × 10⁻⁶ (U + 1.98)³; 0.24 % at the windiest 7.9 m/s), and a sea sheet whose wind never passes the onset draws with
the material WITHOUT the whitecaps (`LadderFadeKey::foam`, the `SEA_FOAM` define; a pixel's wind blends its vertices', so it
never passes their strongest); the open sea's wind is 2.3 m/s at the median and 4.9 at the 95th percentile, so most of it draws no whitecaps. Tests:
the whitecaps' share at 10 m/s 0.68 % against the law's 0.80 %, fresh foam on 0.44 of the white; `the_half_floats_round_to_
the_nearest`; `vd-client` waves 9 of 9. MEASURED AFTER (back to back): the calm sea stand's main pass 18.89 / 18.67 /
18.81 → 18.98 / 18.61 / 19.01 ms (the cost gone where no whitecap forms); the 6.4 m/s daylight sea on the window's path 9.04 /
11.06 / 9.85 → 9.85 / 8.76 / 11.74 ms (inside the shared machine's noise). PICTURES: the whitecaps irregular white flecks on
the breaking crests, a few in view at 6.4 m/s (0.06 % by the law), dim at dusk (the sun 5.5° up); the calm sea none. OWED:
the owner's look; THE HEIGHT NEAR THE EYE needs the owner's word (the sheet stands on the floor's lattice: 4 m triangles over
the 2 km sea, rung 2 the finest drawn; a dense water grid near the eye amends W18 there).
- 2026-10-24 — RULING B129 ("Wait for the water volume" / "Commit now"): the waves' height waits for the water's own volume
(B99 step 4), W18 stands; the whitecaps (S4) committed; the owner's look at them in the window owed.
- 2026-10-24 — THE FAST-SPEED STEP, PART TEN: THE SEA'S SHEET THINNED, THE WAVES AT THE WATER'S LEVEL, THE GROUND'S COLOUR
NOT SENT (the owner: "We need to make existing terrain and water super performant and believable"; NOT committed). THE
MEASUREMENT FIRST: the per-pass stamps (`VD_GPU_CLOCK=passes`) named passes the frame does not run and moved their labels
between runs, so the GPU's own record was read instead — Metal System Trace attached to the capture client after the settle
(`xcrun xctrace record --template 'Metal System Trace' --attach`; the encoders joined to the GPU's intervals by encoder),
in ms of GPU time a frame on the window's path. AT THE SEA STAND: vertex 14.6 (main 6.76, prepass 6.43), fragment 12.3 (main
5.45, the reconstruction 1.92, the sky 1.39), compute 4.6 (wgpu's own staging copies "Blit Command 0" 2.7 — ~104 a frame,
~11 µs each, and one of 0.6–2 ms nearly every frame; the atmosphere's tables 0.88); the per-pass stamps themselves ~1.2 ms
(a measurement's own cost, absent from the game). `chunk_bench --draw-census` (new): at the sea stand the ground draws 3.86 M
vertices (0.92 M skirts) and 6.26 M triangles, THE SEA'S SHEET 7.95 M vertices and 15.3 M triangles — the floor's own
lattice over a floor the deep cut leaves undrawn (rung 0: 0.76 M sheet vertices over 0.10 M drawn ground). (1) THE SHEET
THINNED OVER THE DEEP SEA (`chunks::thin_sheet`, B127's fold and idle rebuild): only among vertices whose water draws as the
deep sea's (`sheet_vertex_deep`: the floor's tint under 5 × 10⁻⁴ by the shader's own paint and optics — `PAINT_*`,
`WATER_*`, held equal to the shader's by `the_sheets_thinning_reads_the_shaders_own_paint_and_optics` — at both ends of the
hand-over with the sun overhead, about 115 m over soil, 223 m over rock, 281 m over snow; and deeper than the waves its wind
raises reach, `8/k_p`); every vertex of a triangle touching shallower water locked, the seams and quarter lines locked as
the ground's; the realm's snow line rides the build job (`ChunkJob::snow`). The bench: the sheet 7.95 → 3.61 M vertices,
15.3 → 6.65 M triangles; the GPU's record at the sea stand: vertex 14.6 → 9.3 ms (main 6.76 → 4.32, prepass 6.43 → 3.02);
on the plain capture path (no reconstruction) the main pass 18.55 → 12.08 ms (medians of 20 seconds). On the window's path the
frame barely moved (the vertex work overlaps the fragment work there). PICTURES (the plain path, the waves' clock held): two
runs of one build 59 pixels by one level; thinning on against off 483 pixels past 2 levels, 13 past 8, at most 14, all in the
nearest water — the finest ripples' highlights a few levels apart (the positions interpolated over larger triangles), the
same at 8× to the eye. (2) THE WAVES AT THE WATER'S OWN LEVEL: the vertex stage sends how far along its radial the hand-over
moved the vertex (the morph, the sink, the arrival ramp; the wind's fourth word) and the fragment reads the waves at the
water's level — before, the plane waves' phase moved with the sink across a rung's hand-over band. (3) THE COLOUR NOT SENT
FROM A PIECE THAT PAINTS FROM ITS DETAIL MAP (its snow word in the tangent's fourth slot): at the walker's stand the main
pass's vertex stage 8.35 → 7.34 ms (the GPU's record; the prepass, already cut to its own small output, 3.2 ms); the pictures
as two runs of one build (1 900–2 120 pixels, the ridges' run-to-run flecks). Also: the sheets' vertices in the stamp
(`sea_vertices`). Tests: `vd-client` 446 (the sheet's deep thinning and its locks, the floor's tint law), `vd-client-render`
20 (the shader's constants), `vd-devproto` 31; clippy clean on all three and the benches.
- 2026-10-24 — THE FAST-SPEED STEP, PART ELEVEN: THE AIR'S STILL TABLES BUILT ONCE; THE FAST FLIGHTS AFTER PART TEN (the
owner: "Go through your optimisations recommendation. Again, we need to be sure that there are no visual degradation even
on the fast fly"; committed on the owner's word "Do 1-4 please"). (1) THE AIR'S STILL TABLES (the vendored tenth change, `vendor/bevy_pbr/PATCH.md`): the
transmittance and multiple-scattering tables read only the air's radii, the ground's albedo, the medium's tables and their
own sizes, yet were built every frame; each view now keeps its pair, keyed by every word they read, built again only when
one changes. The GPU's record (Metal System Trace, the walker's stand, the window's path, 64 frames): the tables' pass 0.70
→ 0.34 ms a frame. Pictures: the plain path at the sea stand 27 pixels by one level, at the walker's stand the run-to-run
flecks (1 770 pixels); the window's path 1.72 % of the pixels past two levels against 1.60 % for two runs of ONE build, the
sky identical. (2) THE TRACE'S COPIES EXPLAINED: the ~2.5 ms of "Blit Command 0" and the probe camera's own ~9 ms main pass
are the headless capture's (its image copiers read the display picture, the probe and the render picture back every frame,
the motion and depth with them); none runs in the window. (3) THE STARS' CPU CUT REFUTED by the law's own numbers: a
Sun-like star stays over the cull level to ~800 000 light years, so a cut by amplitude removes almost nothing; the stars'
0.8 ms of vertex work is the 600 000 corners themselves (a per-star compute pass that draws only the visible stars is the
lever, priced ~0.6 ms, not built). (4) THE FAST FLIGHTS (`fly4e.sh`, part nine's build against part ten's and eleven's, on a
machine loaded by other programs: load average 17–42, the builders 47–66 pieces a second against 410–500 in the earlier
flights): at 20 km/s the holes past 100 pixels — part nine 1 flight of 9 (226 px), the new build 3 of 6 (561, 1 280,
2 443 px), the new build with the thinning off (`VD_TERRAIN_THIN=0`) 0 of 3; every one at 24.5–26.5 s of the flight and
the SAME DEFECT in both builds: a coarse rung-11 stand-in ~70 cells out, sunk by its rung's sink (`chunks::stand_in_sink_m`,
kilometres at rung 11), in front of rung-9 ground whose skirts hang as curtains and stop short of it, the sky seen under
their foot. Neither the sink nor the skirts read the thinning; the difference in counts is not significant (p ≈ 0.1); the
urgent backlog the same in both builds (rung 9's peak 35–163 against 39–173). `chunk_bench --thin --sheet-check` (new): at
the sea stand 2 190 pieces with a sheet, 0 of 545 511 outline edges lost by the sheet's thinning, no triangle turned at
rungs 3–11 (at rungs 0–2 the sheet's coast sides face against it before thinning too: 29 147 → 18 672 triangles at rung 0,
their area 617 → 944 m²; the sea stand's pictures unchanged). The stand-in's crack REGISTERED (DEFERRED: the loading
limit's starved crack). Flights at 1 / 3 / 10 km/s within the control's spread.
- 2026-10-25 — THE FAST-SPEED STEP, PART TWELVE: THE STARVED STAND-IN'S CRACK CURED; THE ONE GEOMETRY PASS (T3); THE
STARS CULLED (the owner on the recommendation — the crack, T3, the stars' pass: "Do 1-4 please"; committed on the owner's word "Commit"). (1) THE
CRACK: a late chunk opens the quarter of the NEAREST DRAWN coarser column (`vd_client::arrival::opened_quarter`, used by
`open_quarters`), not only the next rung's, so ground two or more rungs up stands at its own height over finer ground that
has not arrived. Alternating 20 km/s flights on a loaded machine (load average 30–41, the builders 51–58 pieces a
second): the control's worst holes 4, 4 and 1 482 px, the cure's 12, 7, 8, 8 px; the widest pop 28–31 levels against
22–29. (2) THE ONE GEOMETRY PASS (route G2; the window's default under the reconstruction, `VD_DEFERRED=0` off): the ground
draws once, in the engine's deferred prepass, lit once a render pixel; the vendored eleventh change (the light pass's
rectangle and viewport, the masked deferred skip); the sea stays forward, and `forward_prepass.rs` draws the forward
materials' prepass on a deferred camera, which the engine skips. The window's path, the GPU's record: the walker's stand's
vertex work 17.5 → 13.4 ms, the sea stand's 12.8 → 9.1 ms and its fragment work 13.9 → 10.9 ms; the pictures on the same
geometry within two runs of one build (the walker 0.145 % past two levels against 0.103 %, the far stands within one
level); every pixel with a depth holds its motion; flights at 1 km/s with no hole. (3) THE STARS' CULL (`star_cull.wgsl`):
the stars' vertex work 0.80–1.10 → 0.013 ms, the pictures within the noise. Tests: `vd-client` 447 (with the quarter a late
chunk opens), `vd-client-render` 20; clippy -D warnings clean on both. OWED: the owner's look in the window; the moving-eye
gate and G-NO-STALL's reading on the owner's word (B74); a sea flight (the flight tool boards a hull).
- 2026-10-25/26 — RULING B130 ITEM 3: THE WATER'S OWN SURFACE (THE TOP), BUILT BEHIND `VD_WATER_TOP=1` (NOT committed; the
build plan `docs/investigation/2026-10-25/water_top_build.md`, steps T1–T4 and part of T5–T6). Every cell over a wet column
reads its gap to the higher of its ground and its water's level (`vd_recipe::cell::top_gap_code`, `vd_terrain::lattice::
top_box`), one extractor draws ONE surface (`vd_terrain::extract::extract_top` with each vertex's wet share), a column asks
the slices of that surface (`vd_terrain::digest::surface_column_top`), and the client splits it: a triangle with a dry
vertex is the ground's, every other the water's, on the top's own vertices (`vd_client::top`). TWO DEFECTS FOUND IN THE
FIRST PICTURES AND CURED: (1) the span gave a wet sample the ground's margin, so a flat sea asked the floor's slices —
now a wet sample is the level, exact, with no margin; (2) the shore group's one vertex stood up to half a cell over the
level, so the water seemed to climb the hills' foot 2–3 px at 2.8 km — now a shore vertex stands ON THE WATERLINE (where the
ground meets the level inside its group, `shore_vertex`). The instruments counted open water as empty pieces (cured: empty =
neither ground nor water). MEASURED (the sea stand's login recording, `chunk_bench`, 5 workers, top off → on): 3 982 → 2 654
pieces, 929 → 121 drawing nothing, 20.9 → 16.9 M vertices (ground and water), 35.6 → 23.8 s of building. PICTURES (the
reconstruction off, the one geometry pass on; past 2 levels against the top off): the coast seen from the sea, turned to its
hills, 0.064 % (0.316 % before the waterline's cure), the side coast 0.041 % (0.212 %), the sea 0.259 % (the near waves'
grain over new vertices), the windy sea 0.005 %, the basin 2.5 % (the waves' seed, ≤ 4 levels), the walker 0.151 % (single
pixels, no water in the frame). A lake district 350 km inland (the 8 km mask's lakes) draws NO water with either path at
2.7 and 5.7 km up — those 8 km lakes drain at their 128 m spill (B115). THE DEEP LAKE (34 311 km², 2.5 km deep, its level
900 m under the sea's, in a dry basin) from 200 m over its water once its 128 m tiles were solved (this store holds no far
lake list: B116's list waits for every lake's tiles, hours of the shard's background work): top off → on 15.36 → 10.44 M
vertices, 4 697 → 3 022 pieces, complete in 40 s (never with the top off), 0.116 % past 2 levels, the shores alike, no water
face beside the dry floor. OWED: the flights (T7: rung changes, holes, pops, the frame's cost), the owner's look and word (T8). THE
MOVING-EYE GATE WITH THE TOP ON (2026-10-26) NEVER FLEW: the test's own home solve 3 613 s, the cluster's home solve 8 177 s,
and two far planets (`Planet(17313999383825979787)`, the desert world `Planet(17782101822166660494)`) not landed by the
wait's 9 000 s deadline — no leg flew, T7 still owed; how to fly it (a longer wait, or the far planets solved once and the
gate's stores taken from them) is the owner's choice. THE WAVES' HEIGHT ON THE TOP'S OWN VERTICES (slice S5,
B128/B129; 2026-10-26) BUILT behind its own switch `VD_WAVE_HEIGHT=1` (with the top): the motion rows, one vertex sum for
this frame and the frame before, the shore still by McCowan's 0.78, the culling box grown by the motion's bound, the sheet's
thinning locked where the waves move a vertex past the fold's tolerance. MEASURED at the windy sea 10 m over the water
(7 m/s): summed to ~300 km the frame 33.8 → 65.1 ms; with the least motion drawn a quarter of the screen's pixel (and no sum
past the whole sea's σ, the frame before read only where it differs) 20.1 → 28.6 ms (29.5 on the final build), the picture
against a sixteenth's past 4 levels on 0.07 % of its pixels; the top alone is the old sheet's cost and picture. OWED: the
height's cost (each band's strongest directions in the vertex stage, measured against the look), T7, the owner's look.
- 2026-10-26 — RULING B131: CLOUDS FIRST (the weather design's questions checked against the rulings since 2026-10-08;
the owner: clouds first as look from the planet's climate, ported from open source, the design's defaults, the cost benched
first). The plan `docs/investigation/2026-10-26/clouds_first_slices.md` (C0 the bench → C1 the climate's cover → C2 shadows
→ C3 the lattice → C4 the far pass → C5 the detail and the orbit). C0 BUILT behind `VD_CLOUDS=1`: one cumulus shell
1.5–4 km over the sea's sphere, Wicked Engine's march (MIT) with the vendored air's light, the droplets' laws (Stephens'
extinction, Jendersie & d'Eon's phase), eight Wrenninge octaves, a quarter-display march composited after the
reconstruction; the bench's synthetic cover. PICTURES: a broken deck from the sea stand and from 6 km; a flat fog bank at
the default spawn; NO CLOUD FROM 400 km (CR2, slice C5). COST by absence at 1284 × 720: +0.1 to +1.0 ms (the runs' spread
±0.5 ms); the precise reading (the march's own timestamps) owed before C1. The waves' height and the water's top stay behind
their switches for the owner's look.
- 2026-10-26 — RULING B132: THE OWN ASSEMBLY STOPS (the owner on C0's carpet: "absolutely not believable"; "Let's go with
takram clouds"): TAKRAM'S THREE-CLOUDS (MIT) PORTED WHOLE behind `VD_CLOUDS=1` — K2 their four textures, march, defaults and
composite with the air's tables for the light (cumulus fields from the sea stand and from 6 km; grain; nothing from orbit);
K4 their temporal resolve (the grain gone); K3 their Beer shadow map with its structured sampling, three cascades of 512²
concentric round the eye on a lattice standing on the planet, re-marched only where a square or the sun moved, read by
the clouds' march (their dark bases) and by the sun's light on the ground and the sea (the vendored twelfth change). The
pictures, the prices and the interims: the plan's progress, `clouds_first_slices.md`; DEFERRED's THE CLOUDS. K5: the view
from orbit (the air in front by the air's own march, the sky's light by height and sun at every cloud, the step held inside
a layer) and the weather on the planet's two planes (takram's cube faces stretched it into streaks across an edge). NEXT:
C1 the planet's climate as the weather — its cover law waits for the owner (the design's RH_c source is a vertical profile,
and the climate holds a column's saturation, not a layer's humidity).
- 2026-10-27 — RULING B133 (the owner's orbit picture the bar): C1 MEASURED then BUILT end to end (the record's version 2,
the coverage table) — on the column's saturation the law leaves the world nearly clear (18 % of the globe, the land 6 %),
so its cure is the owner's word; THE CLOUDS' SHADOWS AT EVERY HEIGHT built (the map round the eye's foot sized by its
height); takram's sky term ported as written (the clouds' shade brighter). `clouds_first_slices.md`.
- 2026-10-27 — RULINGS B134–B148 (the turning planet, the star system's physics, the weather's foundation): the almanac off
the told row; WP2 begun — the storms' laws on the body's own facts (`vd-weather-shard`), the list of storm systems as a
closed form of a secret epoch and the tick, each storm fixed at its birth (no storm pops when the season moves), the
shard's weather step on the almanac and the told turn, the epoch from the OS's entropy kept in the realm store. THE
CHECK (B148): on Earth's words an aquaplanet holds ~4 lows and ~4 highs a hemisphere (3.6-day lives, ~920 km, 12 m/s) as
published; the home planet is CALM BY LAW — its yearly evenness, its sea's seasonal swing (±9–14 K at the poles), its warm
summer pole and its weak storms agree with published high-tilt runs (Ferreira et al. 2014 at 54°); the land's swing about
half the large-continent runs' (registered). NEXT: the lane (WA1), the census, then the clouds read the list (WP3).
- 2026-10-28 — RULING B149 (the far look first): WP3's storms' clouds and the lane built (the weather design §17.9); C5's
far look built headless — the march's first step held to the layer (from 8 000 km it started under the ground), the gap
between the layers crossed to its edge (the rings), the two-state mean in the shadows and the far field, and THE PARENT
FIELD (Wood & Field 2011's cloud-size law on the sphere, the climate's mean cover kept exactly): cloud masses and gaps at
every scale from 8 000 and 1 500 km. FOUND: the clouds too dark from above (takram's octaves 0.29 against the two-stream
law's 0.62–0.90; the owner's word owed); a nearly clear place draws haze; AND A GROUND DEFECT — at the 1 500 km stand
(`4375669.7, −2040408.3, −6179580.3` in the home planet's frame, looking down) black holes stand in the ground (chunk-sized
squares and a coast-shaped region), with the clouds off as well: a hole is a defect (F9), registered here, its cause owed.
`clouds_first_slices.md`.
- 2026-10-28 — RULINGS B150–B151: the clouds' light by the two-stream law (takram's octaves could not be fitted: they saturate
past τ ≈ 3) — from 60 km the cumulus tops 129 → 187 in display luminance, from orbit 130 → 165–170, from the ground the bases
light grey; no sub-visible cloud (the 60 km clear gap sharp); residuals registered; the owner's look owed.
`clouds_first_slices.md`.
- 2026-10-28 — THE CLOUDS' SHADOWS FROM SEVEN HEIGHTS (330 m to 1 500 km, as drawn and with the clouds hidden, headless): the
shadows sit beside their clouds at every height; C5's far shadow texels read their cover 5 600 km off (from 1 500 km the
shadows under a cloud mass vanished) — CURED; registered: soft shadows near the eye (116 m texels), the blocky ring of the
second cascade from 150 km, the far texels' speckle. `clouds_first_slices.md`.
- 2026-10-28 — RULING B153: the shadows' nearest texel the penumbra (9 m against 116 m; six cascades), the light a cloud
passes on the ground (shadowed/sunlit 0.25 → 0.59 from 330 m, less blue), the cover map (the march 23.7 → ~8–13 ms at
50 m), and THE CLOUDS MOVE (carried by the climate's wind, renewed over each scale's eddy turnover). `clouds_first_slices.md`.
- 2026-10-28 — RULING B154: the clouds' optical depths measured (bodies τ 20–50, cores past 50; shadows 0.39 of sunlit at
20–50, the law's) — the adiabatic water law not built now, owed for its own sake; the motion recorded. `clouds_first_slices.md`.
- 2026-10-28 — RULING B155: the clouds by season (the record's sixteen seasons' cover at the sky's own λ, read off the drawn
orbit: −83.2757° against the shard's −83.2756°). REGISTERED, a defect seen twice: a login drawing its body from the wrong
place (43 879 km instead of 8 000 km on a fresh cluster's first login; a far planet from 33 000 km on a second login), its
cause owed. `clouds_first_slices.md`.
- 2026-10-28 — RULING B156: each season's wind crosses (the climate record's version 4, 1.39 MB); the clouds drift with the
season's wind. CURED on the way: a recomputed wind was never committed to the realm's store (the landing commits its rows).
`clouds_first_slices.md`.
- 2026-10-28 — RULING B157: the clouds' leftovers by law (the droplets' phase on the δ-scaled beam, the adiabatic water by
land and sea, the powder named, the clouds in the sky's light, the far fold, the poles, the anvils; the streaks gone).
CURED on the way: water pieces built before the season was read stood dry for good (a pale veil over the sea from orbit,
bounded by the pieces' edges) — a season read now frees the waiting pieces. From orbit the clouds read 7 % dimmer by the
droplets' law. `clouds_first_slices.md`.
- 2026-10-28 — RULING B157 (the water): the glides over the sunlit sea pass (no hole, no more frame-to-frame change than
the old sheet at ~300 and ~1 400 m/s) and the cost is measured (the window's path at a windy sea: 22.3 → 32.0 ms at 10 m,
26.5 → 33.7 ms at 100 m; one motion sum a vertex owed) — BUT THE DEFAULT IS HELD: from 8 000 km the top's far rungs draw a
coast's shallow sea as land (both paths draw it as sea from 400 and 60 km; W16), the cause owed. The vertex sums a band's
directions until the rest move it by under half the least motion drawn (a fixed share was measured lossy); the waves read
the season's wind. `water_top_build.md`.
- 2026-10-29 — RULING B158: THE TOP'S FAR COAST CURED (a shelf shallower than a gap step tied the extractor's codes and read
dry: 8.6 % less sea at rung 14 from orbit; each column's side now its own word, W18 — within 0.5 % of the old sheet's sea,
the orbit's picture 4.4 → 1.4 % past 8 levels); THE WATER'S OWN SURFACE AND THE WAVES' HEIGHT ON BY DEFAULT. ONE MOTION SUM A
VERTEX PRICED: the prepass writing each vertex's motion for the picture's pass was built and REFUSED (the frame 32.0 → 43.5 ms:
a storing vertex stage is far dearer here, and the slots went to the coarse sheets first); the compute form's price in
DEFERRED, the owner's word owed. `water_top_build.md`.
- 2026-10-29 — RULING B159: B157–B158 committed (`17c7c3d`); the clouds' parent breaks at the body's synoptic scale (the climate record's version 5, SL6 yes; 4 598 km on the home planet); the climate's and the clouds' speed and the low sheets' laws under way (the clouds' slice log).
- 2026-10-31 — RULING B160: THE BLACK GROUND FROM 1 500 KM (registered 2026-10-28) CURED — three defects: the client refused a
realm whose surface came before its parent's charter for the whole session (the home planet undrawn in 3 logins of 4; now it
waits), the loading screen went on the first frame with that body missing (now it waits for it), and the vendored air rebuilt
its sky-view frame on the GPU from the camera's forward, a zero vector for a camera looking straight down — the sky light took
not-a-number texels and every lit ground pixel drew black (MEASURED looking straight down: 100, 400, 8 000 km clean; 1 500 km
all land black, 3 000 km the far land black; tilted 1° clean). Every reader now takes the frame the table was drawn in,
orthonormal at every view. THE CLOUDS ON BY DEFAULT with the climate's cover (the owner's word). The clouds' slice log.
- 2026-10-31 — RULING B161 (the owner in the window: "movement is still very discrete"; "are you sure that the height of the
clouds is enough"; "Proceed"): the window ran 10–14 fps inside takram's low layers (750–2 200 m over the SEA, so on ground a
kilometre high they lie on it); the shadows glide under a still eye (MEASURED); the clouds' cost timed by its parts and cut
where the picture holds (the cloud under a sample from its own column, one reading of a place); the small clouds' flicker in
a fast flight FOUND AND CURED (the field's drift wind read from the climate in full precision, never from the cover map's
bake); the clouds' base by the lifting condensation level over the ground BENCHED (`climate_bench chain-lcl`: the surface
humidity gives the sea 429 m, the land 1 600 m) — its data crossing an SL6 ask owed. The clouds' slice log.
- 2026-10-31 — RULING B161 (4), SL6 YES ("Yes, build it"): THE CLOUDS STAND ON THEIR FLOOR — the climate record's version 6
carries each cell's condensation level each season (Romps 2017 on the surface humidity; the shard recomputes at load), the
client stands the low and middle layers on its own ground plus that level; from a plain the cumulus stand overhead (takram's
layers sat at the eye on ground a kilometre high), the owner's view's frame 94 → 38–53 ms. The clouds' slice log.
- 2026-11-01 — the owner's window flight (orbit and two low views): THE CLOUDS' BLINKING FROM ORBIT CURED (the march stopped at
one render pixel's depth, a pixel off its ray under the reconstruction's jitter: whole regions of cloud over the sea vanished
in some of the jitter's 18 phases, blocks up to 46 levels; now the farthest depth of the 3 × 3 round the ray stops it: under
2.8). OPEN: the flat base (one base per floor cell: the deck's underside one plane, the far band's lower edge a ruler line) and
the shadows' look near the ground. LATER THE SAME DAY: THE SHADOWS' GRID CURED (the owner's near blotches were cloud shadows,
not the ground — no cloud stood over the spot at the retake; on held clouds a map four times finer drew other shapes, so the
map's 7 m grid decided them; now each texel is the mean light of four lines, the noises read at the level each line's spacing
resolves, and the cascades re-marched by their residual drift); the flat base's parcel law gives 10–30 m (not the cure), the
air's shadow reverted (≤ 9 levels there). THEN RULING B162: each cloud on its own base and top by the boundary layer's laws
(the climate record's version 8; the owner's s2 view: the flat deck became a broken field at several heights, its far edge
ragged); OWED: the visible cover with the thinner columns, the owner's look. The clouds' slice log.
- 2026-11-01 — RULINGS B163–B164 (the owner in the window on the law's depths: "It's way worse now - clouds became super dark and
thin" → "Can we add those inputs?" → "Yes please, fix it" → "Bench now, move later" → "Design first, then build"): THE CLIENT'S
INTERIM (takram's 1 450 m depth, the law's bases' spread); the clouds' law at the day's height and with the ice's heat (the climate
record's version 9; land's depth median 625 m, sea 375 m); NO CRATE runs a whole atmosphere fit for every body (searched: the
planet-generic models cost tens of minutes to hours a planet, machine-dependent bytes); THE CAUSE of the thin clouds is the
climate's evaporation (Priestley–Taylor's, energy alone) and its named surface humidity — the bench refuted the humidity split
inside the clouds' law (31 % saturated) and the trade-wind layer over land (its inversion at 40 km at noon); ONE DESIGN of the
climate's boundary layer is owed with reviews before more code (the radiative cooling per cell, the inversion by the cumulus'
tops or the land's day, deep convection's ventilation, the wind); the chain on today's law (the same bytes); the bench code
parked. The clouds' study §5c–5e.
- 2026-11-01 — B164's DESIGN, REVISION 2 (`docs/investigation/2026-11-01/climate_boundary_layer_design.md`; research notes
`bl_research_radiation.md`, `bl_research_closures.md`): one continuous boundary-layer law for every regime (Emanuel, Neelin &
Bretherton 1994's weighted mean; the cumulus layer's air entering the subcloud layer, Neggers, Stevens & Neelin 2006; the layer's
top by its own entrainment; the stratocumulus by Bretherton & Wyant's energy balance; deep convection's downdraughts by moist
static energy), the sea's skin by its energy budget, the cooling per cell by the column's budget (the water molecule's law for its
shape), the land's day in two branches by the body's own day; two adversarial reviews of revision 1 (21 defects) answered; ten
questions owed the owner's word; the world moves only with the wind's cure.
- 2026-11-01 — RULINGS B165–B173 (the boundary layer's design accepted → "Energy closure next" → the two-layer climate's design
`docs/investigation/2026-11-01/two_layer_climate_design.md` accepted, "build it" → "Solve layer in the step" → "Step the water"),
ALL ON THE BENCH behind `SeasonState::layer_law` (the game's path the same bytes, checked by `chain-bl` after stage A′):
the cooling per cell (aquaplanet 1.30 K/day, home 0.76); STAGE A′ — the slab and the air apart, the energy gate exact (95.5 =
95.5 W/m²), latent 70–95, sensible 17–26 W/m², the surface RH 0.7–0.99, the slab over the air 4–6 K; THE SETTLE GATE FAILED in
every variant (the carried layer, its relaxation, the downdraughts, convective quasi-equilibrium, the layer in the step: the
rain's change 10–15× its stop for 30 calls) — the cause the evaporation–water loop solved a season a call (design §11.6–11.7);
B168 THE WATER STEPPED through the year beside the slab and the air (`vapour::Forcing::step`, the sea's `A − B·W` implicit in the
step's water); the vapour meets its stop every step in ≤ 62 sweeps (not the main cost; a two-layer call 30–120 s against
today's whole chain 17 s). THE GATE (design §11.8): the water stepped still rings (7–25×), with the radiation in the step too
(5–14×); WITH THE WINDS HELD IT SETTLES AND THE SETTLE GATE PASSES (air 0.02 K, slab 0.04 K, rain 0.001 mm/day; latent 92.7 +
sensible 19.1 = 111.9 W/m²); the winds accelerated across calls (Anderson's) do not settle — THE LOOP LEFT IS THE WIND'S (the
bulk law reads the wind, the cells' winds solved a call behind); THE WINDS STEPPED (`VD_BENCH_WIND_STEP=1`) made it worse (no
year periodic in 400 years, a ~26-day oscillation, the air swinging 4–7 K: it takes `L·E` the step the water evaporates); the
free troposphere's RH over saturation (to 2.2×) REGISTERED. B169 ("Heat at the rain"): the air takes the latent heat when the
vapour leaves the column (`VD_BENCH_RAIN_HEAT=1`: `L·E − L·ΔW/Δt`), benched with the season's and the stepped winds: no change
(the term vanishes in the season's mean); THE ROOT FOUND — a double ITCZ (two upward crossings in 75–100 % of the steps) under a
cells' law that kept one rising branch chosen all-or-nothing (the winds jumping ~11 m/s). B170 ("Both branches"): every upward
crossing a rising branch weighted by its ascent (`VD_BENCH_BOTH_BRANCHES=1`; Bischoff & Schneider 2016, Neelin & Held 1987) — the
flip gone, the calls still ring (rain 6–24× its stop); with the winds stepped no year is periodic (the year's change 3–23 K after 40
years; the equator's air 293–304 K over a 299–302 K sea, above it in 7 of 64 steps): the air's own swing, no convective
quasi-equilibrium or weak temperature gradient to hold it (design §11.10). B171 ("Build stage B"): the air held on each
cell's own moist adiabat where it convects (`VD_BENCH_QE_AIR=1`) MEASURED INFEASIBLE — the moist energy's diffusion couples
neighbouring air at ~850 W/m²/K (170× the column's capacity over a step), so holding one cell on its adiabat against
neighbours 0.1 K apart costs ~67 kg/m² of condensation; 89 % of the cell-steps ran dry, every step met the 200-pass bound, the
state went not-a-number (design §11.11). B172 ("Flat tropical air"): the band within the equatorial
deformation radius one air temperature a step by its whole energy budget (`VD_BENCH_WTG=1`) — the local swing gone (the band's
air 297.07–297.49 K over call 2's year with the season's winds), BUT the calls still ring and diverge (rain 9–32× its stop, the
winds 9 → 21 m/s), and with the winds stepped the band swings 294–302 K and runs away (the year's change 126 K): the loop left
is the winds solved outside the step they drive (design §11.12). B173 ("Park two-layer climate for now"): THE TWO-LAYER CLIMATE
PARKED — the game keeps today's chain, the clouds' interim stays, the bench code stays behind its switches (the temporary
`[[example]]` names `climate_trace`/`climate_rad`/`climate_hold` removed at B174's commit); the low sheets and the
layer's humidity (B159 item 3) open. The world does not move.
- 2026-11-02 — RULING B174: the next big thing recommended — the ground's surface by law (B99 step 4's substance half); the owner
asked to draw with textures from the start rather than colours: the laws of what the ground is (substance, wetness, cover) are
built once, only a colour-only drawing would be thrown away, so the drawing is designed as the final textured one; B36 Q14
ANSWERED — THE ART IS PHOTOREAL ("Yes Crimson Desert, hyper-realistic"); the owner's Unity package on this machine is only "Feel"
(no use here). THE MOVE TO BEVY 0.20.1 NOW, IN ONE STEP ("Commit, straight to 0.20.1": 0.20.1 and a stable `bevy_egui` 0.43.1
published since the migration design; amends B75 and the design's road (b)), its S0 first; THE SURFACE DESIGN BESIDE THE MOVE
(documents only, reviewed). One local commit of everything since `17c7c3d`.
- 2026-11-02 — B174's COMMIT `ebe1e95` (local, no push; the lint's float-fence breach in the parked bench and two examples that
no longer built fixed in it). THE MOVE'S S0 MEASURED (the migration design §12): the shipped GPU recipe on naga 30.0.1 and the
real self-check on the M4 Pro GREEN (0 of 30 752 columns and 6 815 744 cells differing); the GPU clock's own form GREEN on wgpu
30.0.1 (the stamps follow 4× the work, ratio 3.85); a cut module held by its error scope GREEN. FOUND: Bevy 0.20 drops naga_oil —
our 18 shaders' 265 directive lines go to WESL, and the sky patch (+1 425 lines with the cloud shadows) is re-based onto the
WESL atmosphere; the re-estimate about 23–35 working days. The surface design's research running beside (documents only).
- 2026-11-02 — THE SURFACE DESIGN (B174) at revision 2 (`docs/investigation/2026-11-02/surface_design.md`): four readers, two
adversarial reviews (8 blocking findings between them), answered: THE SHARD COMPUTES THE STATIC SUBSTANCE at the finest level it
solves and folds it by rule M (a post-pass over the stored heights under its own SURFACE_VERSION; the far shares per 8 km node);
SNOW AND WETNESS BY SEASON A LOOK-ONLY LAYER; the bare rock by the measured exposure (E/P₀) and the threshold slope, benched
against today's first; the laws with no published form OUT (sand seas, the ice's history, the joins); the near view's mean the
far colour within a measured bound (the coverage-preserving blend, the remainder term, position-only hex weights, the shard's
fold); 14 owner questions (Q2 amends B41/B23 item 3 for plants, Q4 amends B105 Q4, Q11 amends B99 item 3, Q7 amends B107
item 4; Q13 the texture chart). THE MOVE: UP1 (Rust 1.97.1) and UP2 (glam 0.33.12) done, nothing committed (DEFERRED
D-BEVY-020).
- 2026-11-02 — RULING B176: the surface design's Q2 (Earth's plant laws the stated model; amends B41/B23 item 3 for plants), Q11
(the substance laws and the textured drawing before the base freezes; amends B99 item 3) and Q13 (chart-free materials) ruled as
recommended; the other questions wait for the owner's reading; the move continues (UP3 next).
- 2026-11-03 — THE MOVE TO BEVY 0.20 COMMITTED (`ebfc1d0`: the shards on bevy_ecs 0.20, the window on Bevy 0.20.1, the 18
shaders WESL, the vendored air re-based); RULING B177: the owner's window look on 0.20 given (clouds and water once the home
planet's climate record was in the store); the suite and coverage at the base freeze; the surface design's questions ruled one
by one before any substance-law code; no Fab library, CC0 first (gaps: natural basalt, granite, limestone, shale, salt, ice).
- 2026-11-03 — RULING B178: the surface design's open questions ruled one by one — Q1 life a charter word (law + seed), Q3 the
season record, Q4 the surface plane (on its measured size), Q5 the far shares (now), Q6 grass as art clumps, Q7 CC0 where very
high quality else bought (buy list: natural basalt, granite, limestone, shale, salt, ice, layered sandstone), Q8 4K as a client
setting, Q9 out until a law, Q10 the rock law benched first, Q12 displacement ≤ 0.5 m; Q14 ONE MACHINERY FOR EVERY BODY — the
fine level on every planet and moon (the sea gate a defect), designed for bodies without water first.
- 2026-11-03 — THE SURFACE WORK STARTED (B178): the owner delegated the texture picks ("pick yourself … I will judge the final
view in window"); 16 CC0 photo-scans picked by structure and scale (`docs/investigation/2026-11-03/ground_material_picks.md`;
the buy list now glacier ice, and salt crust if its stand-in fails the look), fetched at 4K into the library outside git with
their MD5s; THE IMPORT TOOL `crates/surface-import` built (10 unit tests) and run on the first three materials (rock face, soil,
snow at the paint's albedos): every mip's decoded mean within 0.006 of its target, snow's contrast kept 0.94/0.75 in green/blue
by the non-clipping remap. THE FINE LEVEL ON EVERY BODY (B178 Q14) drafted (`fine_level_every_body_design.md` rev 1: the gate is
the charter's water word; at zero water today's steady pass draws 35° cones; the proposal keeps the start ground under the
threshold where no water runs, and continues the craters below 16 km), two reviews running. NEXT: M1's bench pass (the textured
path's cost), then the first textured pairs in the window.
- 2026-11-03 (later) — M1 THE TEXTURED GROUND, FIRST CUT (the surface design §6.3; B178 Q13 chart-free), uncommitted. THE COST BENCH
FIRST (`VD_SURFACE_BENCH=k`, reads at the textured pass's scale and derivatives, weight nought): ~0.09–0.19 ms a read on the
capture's 1 284 × 720 render; the textured pass must stay lean. BUILT (client only, no data crosses): the arrays bound beside the
detail atlas (`ground_materials`, `VD_GROUND_LIBRARY` the library's built folder; without it the paint as before); THE LATTICE
SPLIT per piece (`vd_client::ground_lattice`: the origin in f64 split into the hex lattice's integer base and fraction per period
and body plane, written per detail slot — no float holds a planet-scale number, two pieces name one hex); Mikkelsen's hex tiling
(PCG2D on the global ids), Quilez's biplanar planes, the variance-kept blend, normals as surface gradients; THE MIP BIAS of the
reconstruction on the view (`MipBias`, FSR 2.2's log₂ s − 1); each paint kind (rock, soil, snow) draws its texture in place of its
colour, whose mean IS that colour, so the far picture is today's paint (MEASURED: 0.8 levels mean at the 3.2 km stand). FOUND AND
CURED: (1) rung 0 had no detail map, so the ground at a walker's feet never reached the textured path — rung 0's fine level is now
its own level spread (`vd_client::detail::detail_map`); (2) run-time indexed arrays kept in memory (unrolled: taps, planes,
kinds); (3) THE FAR EDGE BY THE CLIP DISTANCE (design item 12): the discard switched off the GPU's hidden-surface removal and every
hidden fragment paid the texture — now both ground shaders cut a rung by `clip_distances` in the vertex stage, no fragment
discard; the paint's picture unchanged (0.11 levels mean against 0.10 run to run). PRICED (the ground pass, median of nine):
walker 5.3–5.9 → 7.1 ms, 600 m 11.1–12.2 → 15.8 ms (before the clip: +5.5 and +9.4). MEASURED each layer's contrast by mip (the
import report: colour one level until mip ~11; the soil's normals under a level of light past mip ~7). OPEN: the far reads at
600 m (+4.2 ms, ~+7.5 in the full-screen window) — the normals' cut by their measured contrast, the second scale (item 10); the
coverage-kept height blend (item 4), cliffs' strata (item 3), the season layer (item 9); the owner's look in the window.
- 2026-11-03 (later) — RULING B179: the fine level on every body's design REVISION 2 (two reviews answered: A, 1 blocking and 7
major, the 5 % saturation a cap; B, 1 blocking and 10 major, the crater ages, κ's size law, Pike's lunar transition, the 16 m
operator) RULED one question at a time, every recommendation taken; Q4 asked again in plainer words after the owner's
"16m is not the finest for the walker … The laws should be the same despite of the planet/station". NEXT on this thread: the
geometric gate's census (headless, no solve), then the bench of the transient and the crater family on the home moon and the
desert world, the home planet as the wet control; the textured ground's cost cut beside it.
- 2026-11-03 (later) — M1, SECOND CUT: THE TEXTURE ON THE GROUND'S OWN TANGENT PLANE. The parts priced again at 600 m (the
second plane ~2 ms, the normal and surface arrays ~2 ms, the extra hex taps nothing) showed a flaw beside the cost: on body
planes the grain stretched by 1/r_a (up to √3 near a cube corner; ~1.5× at the hill stand, which lies near a cube edge, so two
planes blended everywhere). NOW the hex lattice stays on the body plane (global ids, no seam) and each tap reads the texture on
the ground's own tangent plane (its true offset rebuilt from the ground's normal — the detail map's; the radial was TRIED and
REFUTED: on a hillside it stretched the grain into streaks), one plane except a 0.05 band where the plane switches; the normal
and surface arrays read only to each layer's measured last shown mip (`vd_client::ground_lattice::last_visible_mip`: colour one
display level, normals the slope spread that moves a white surface's light by one level, 2.4/(255·1.055); the import report
carries each mip's contrast). PRICED (the ground pass): walker 5.8 → 7.5 ms, 600 m 9.4 → 14.5 ms, 3.2 km 5.6 → 6.1 ms; the run-
to-run spread of the paint between batches ~2 ms at 600 m. OPEN unchanged: the far reads at 600 m (~+9 ms in the full-screen
window), the second scale, the height blend, cliffs' strata, the season layer, the owner's look.
- 2026-11-03 (later) — M1's PRICE CORRECTED BY A BETTER INSTRUMENT. THE BLINK (bench bit 128 of `VD_SURFACE_PARTS_OFF`): the
textured ground on for four seconds and off for four by the band table's clock, its ground pass read every half second inside
ONE login and folded on the period, a run with nothing to blink giving the fold's own bias (+0.1–0.4 ms). FOUND: for about a
minute after a login the pass falls (12 → 5–6 ms at 600 m) while the ground is thinned (B127), so every earlier reading taken 20 s
after loading carried that drift — the "+4–9 ms" textured prices reported to the owner were inflated. MEASURED after a 90 s
settle: 600 m over hills +1.5–1.8 ms (two runs), the walker +1.2 ms, on the capture's 1 284 × 720 render (≈ +2.5 / +2 ms in the
full-screen window). Within the measured spread: the anisotropy (16, 4, 1), the shader's size (one kind against three inlined),
the header's loads. KEPT: the clip-distance far edge, the unrolled taps, the tangent-plane reads and the normals' contrast cut
(each lawful or a pure speed change, the picture unchanged where it should be); the one-off switches removed.
- 2026-11-03 (later) — THE RELIEF NEAR THE EYE (B178 Q12) DESIGNED, documents only: `docs/investigation/2026-11-03/
near_eye_displacement_design.md` revision 1. RECOMMENDED: relief nodes (CDLOD) on each near rung-0 piece's own cell lattice,
their base the DRAWN mesh by the morph target's own radial hit (a per-piece base map built by the CPU), displaced along the
detail normal by the scans' heights read through the colour's own hex taps, in true metres fitted from each scan's normal map
(the files hold no metres: the publishers normalised them), each octave drawn while its swing stands over one render pixel —
the reach by law ~49 m rock / ~30 m soil / ~10 m snow (ESTIMATE); rung 0 sinks along its normal under it by the ladder's ramp.
ESTIMATE ~74 k relief vertices in view, +0.3–0.8 ms in the window, 14–19 MB, 11–15 working days; POM ruled out at every
distance. FOUND: the snow scan's mean normal leans ~12° (the import report). Four owner questions (grid, metres, reach, contact
shadows); the bench R0 (the import's measurements) first.
- 2026-11-03 (later) — RULING B180 and its first steps. The owner in the window: "it looks ok, but far from believable … only 1
type of texture?" and "maps, so textures looks volumetric". DONE: the substance bench L1a (`crates/bins/examples/
substance_bench.rs`, `docs/investigation/2026-11-03/substance_bench_L1a.md`: the node laws on three stored worlds — home soil
median 1.9 m, bare rock 3.2–6.0 % of the land, the desert world all bare rock, the moon all regolith; defects found: marine
provinces on the waterless desert world, home ice 0.09 % of the land, the regolith's depth undefined under the −2 crater slope);
THE LAW COLOURS (`ground_law_colours.md`, measured spectra under an equal-energy light) ADOPTED for the three paints — the owner
on the pairs: "Better, keep and commit" (B71: the frozen references re-freeze at the next picture gate); ALL SIXTEEN PICKS
IMPORTED at their law colours (`crates/surface-import/ground_materials.json`, the library's `built16/`, 1 GB at 4K; snow keeps
13–34 % of its scan's contrast, salt 41–75 %, by the non-clipping remap); the near-eye relief's design (`near_eye_displacement_
design.md` rev 1) ruled. NEXT (the owner: "Node laws on both hosts first"): the bench's node laws into the generator crate, the
client drawing every kind from the 8 km rows it holds, blended between nodes; then the shard's surface plane; the relief beside.
- 2026-11-04 — THE SUBSTANCES DRAWN FROM THE NODE LAWS ON BOTH HOSTS (B180's "node laws on both hosts first"; ruling B181).
`vd_terrain::substance` (the bench's node laws in the fenced float, 13 tests, the bench switched to it — the census unchanged but
the erodibility's rise, B180 item 1, and the playa as the closed basin's floor only, 2.35 → 0.58 % of the home land); the client's
per-piece material grid (18 × 18 a piece, bilinear between nodes, the remainder at its law colours, at most three textured kinds a
pixel); switch 16 of `VD_SURFACE_PARTS_OFF` draws today's paint. MEASURED: the three belt stands read BARE ROCK by the laws (grey
basement); a soil plain (account 1003) reddish-brown; 600 m +1.6 ms, walker +0.8 ms (blink, both clients in one session).
FIXED on the way: `chunks::the_floor_tints_the_sea_by_the_shaders_law` had gone red with the law colours (a6858a7 changed the
paints without re-running the client crate's tests); its depths restated. A PRE-EXISTING red: `vd-terrain`'s
`fine::tile::tests::a_water_record_carries_its_planes_back…` (fine/ untouched by this work), registered for its own look. NEXT:
the strongest rock at full contrast (B181 item 2), then the far shares per node, the four-tap blend, the second scale, C14.
- 2026-11-04 — THE SECOND SCALE (B182): the strongest rock at full contrast committed (B181 item 2; rock-like at the walker,
still smooth from 600 m: the near scans' 1.8–2.7 m periods fall under a pixel there); three aerial scans imported as variation
layers (`macro_rock` 90 m, `macro_soil` 25 m, `macro_snow` 80 m; the library's `built19/`); the shader multiplies each class's
colour by its scan's LUMINANCE ratio (a ratio by channel carried grass green onto bare rock — refuted) — stony structure from the
air, boulder-scale variation on foot; switches 32 (off) and 64 (colour only). PRICED (blink): +3.0 ms at 600 m, +2.0 ms at the
walker (colour only +2.3 / +1.6). The blink script's fold now skips a phase with no readings (a short warm-up crashed it and left
its client running, losing the next run). NEXT: the dominant class's scan alone.
- 2026-11-04 (later) — THE HAZE'S CUT (B183): `vd_client::sky::haze_words` / `haze_transmittance` (the sky's terms, six steps
inside the air's shell, a test against a fine integration); each layer's contrast curves (colour levels and normal slopes at
mips 0–12) in the lattice's header (nine vec4s a layer now); the shader's `haze_transmittance` and `ground_contrast`; switches
256 (no cut) and 512 (the transmittance as a grey — white near the eye, the law's 0.98 at 1 km). No saving at 600 m (the
second scale's reads in clear air). FOUND: two identical logins differ by ~4 levels on textured ground (the reconstruction's
jitter on fine texture) — the picture gates' tolerance owes it a look; some smoother patches at 600 m owe a look too.
- 2026-11-04 (later) — THE SECOND SCALE KEEPS ITS THREE SCANS (B184): rock-only built and measured (+5.64 → +3.23 ms at
600 m, +2.68 → +2.05 ms at the walker) but it changed the soil's look (53 % of the walker's pixels over 8 levels; plain soil
slopes from 600 m); the soil's colour alone saved almost nothing (+5.34 / +2.54 ms). The owner kept the three scans; the cost
reopens when the other materials are added. Not built: the dominant class's scan alone (one read a pixel, a possible seam
where the class flips) — a candidate for that reopening.
- 2026-11-04 (later) — THE NEAR-EYE RELIEF STARTED (the owner: "Near-eye relief"; B180 item 3): R0 MEASURED —
`vd_surface_import::relief` and `--relief-only`; every ground material's true metres from its normal map (the fit where the two
maps agree best — the design's mean of mips 0–4 refuted: the finest height is noisier than the normals); swings 2–12 cm
(limestone 29 cm), reach 10–23 m on the rocks, 3–49 m on the soils and sand, 78 m on limestone; the design's §12 holds the
table. NEXT R1 (the census).
- 2026-11-04 (later) — THE RELIEF'S R0 REVISED AND R1 MEASURED (the design §12.1 and §13): each OCTAVE of the height scaled by
its own mip's fit (the CONFIRMED height, to be the colour array's alpha; the fourth-order difference); the census at the walker
(`chunk_bench --relief-census`): the base is the DRAWN ground's outermost crossing across the piece's neighbours (`vd_client::
relief::BaseMesh`), within 0.5–2.5 mm at the 99.9th percentile; 50 k–2 M relief vertices in the circle by material. FOUND: up to
48 % of a piece's footprint near the walker holds a HIDDEN CAVE FLOOR drawn under the ground (`sealed_hollows` per box) —
registered. NEXT R2.
- 2026-11-04 (later) — THREE MEASUREMENT FINDINGS (uncommitted cure for the first): (1) THE SIDECAR'S CURVES WERE NEVER READ —
`vd_client::ground_lattice::sidecar_layers` read `colour_mip_levels`/`normal_mip_slope` from inside the entry's `material`, where
the import never writes them, so every layer read as unmeasured: B182's last-shown mip cut nothing and B183's haze cut had no
curve (its "no saving at 600 m" is void); CURED in the working tree (read at the entry's level, with the relief; a measured
entry in the test), not committed; its price at the walker +2.57 → +2.45 ms, its 600 m reading owed. (2) THE WALKER'S PICTURE IS
NOT THE SAME FROM ONE LOGIN TO THE NEXT: the same binary at the same pose two minutes apart differs by 15 levels on average (64 %
of the pixels over 8 levels; at 600 m 4.8 levels), its MATERIALS differing (a rock face's pattern in one login, slabs in the
next) — so a walker A/B across two logins measures nothing; the cause is OPEN (the substance draw's timing against what the
login holds is the suspect: the node book keeps only answered draws, and a piece is not rebuilt when its nodes' rows land).
(3) B184's evidence was confounded by it: the walker pair (53 % of pixels over 8 levels) was two logins — inside this noise —
and the 600 m pair was 35 minutes apart (the world turns). Pairs from now on are taken INSIDE ONE LOGIN (the blink bits, and
`measure.py --extra-shots`).
- 2026-11-04 (later) — THE RELIEF DRAWN AND CASTING (B185; the design §14): R2a built — base maps on their own thread, the nodes
each frame, rung 0's sink, the relief's block in both ground shaders, one render pixel; at the walker 172 nodes, reach 26 m,
±1–2 cm. NEXT: a low-sun pair inside one login, its price (blink bit 1024), R3's gates; the walker's login-to-login difference.
- 2026-11-04 (later) — CONTACT SHADOWS ON BY DEFAULT (B186): priced at the walker +0.37 ms (the relief +0.22, the textured
ground +1.37 on the capture's render); the relief's eye height now over the ground the eye stands on. Still owed: a low-sun
pair (no stand has one near the feet; the hour cannot be set), R3's gates, the walker's login-to-login difference.
- 2026-11-04 (later) — THE WALKER'S LOGIN-TO-LOGIN DIFFERENCE FOUND: A SHADER DEFECT, NOT THE WORLD. Since B183 (`d7a435f`) the
lattice buffer's header holds the curves and then the relief (`detail::DetailAtlas::block_offset`: `(2 + CURVE_VEC4S +
RELIEF_VEC4S) · layers` `vec4`s before the slots), while both ground shaders still read a slot's block after two `vec4`s a layer
— every texture tap read another slot's or the header's words, which depend on which slots a login leased: the walker's
materials changing between logins, straight seams at the pieces' borders. The material map itself was proved identical between
logins (`chunk_bench --material-replay`). CURED in the working tree (`lattice_block` in both shaders, its expression stated to
the shader test), not committed: two walker logins now differ by 0.13 levels (15 before), two 600 m logins by 0.16. EVERY
TEXTURED PICTURE SINCE `d7a435f` WAS DRAWN WITH THE WRONG WORDS — B184's pairs and R2's relief pairs included; redone after it.
SECOND DEFECT, THE RELIEF'S STALE MAPS: a column's base map was made once from whatever pieces the login held then and never
again — a piece built again on the finer ground, thinned (B127) or a neighbour landing late left the relief on an older ground;
MEASURED: at one walker login in three the eye's height read under it (0 m against 4.27 m) and 683 nodes were drawn against 58.
CURED in the working tree (`vd_client_render::relief`): a held, released or re-slotted piece marks its column and the eight around
it stale; a stale column is asked again (one ask in flight a column, an older ask's map dropped), its old map drawn until the new
one lands in its slot; the nodes read the detail slot a drawn piece at the map's own origin holds NOW (the slot and the origin set
the texture's phase together). THE BAND BESIDE THE RULER BALL (the "rectangular step"): CONTACT SHADOWS' (B186) — gone with them
off, there with the textures or the relief off; the only place the march changes the walker's picture (4.5 % of the pixels), the
relief's centimetres shade nowhere; the ruler ball is the capture's instrument (no ruler in the window); at stand 11 (600 m)
and stand 14 the march changes nothing over the same-phase noise. THIRD DEFECT, THE SHADOW MAP'S UNSUNK GROUND: the shadow
pass's vertex (`ladder_fade_prepass.wesl`) never had rung 0's sink, so in the shadow map rung 0 stood at the base over the
relief's dips — CURED (the same sink along the same drawn normal, its carried place in the forward path's motion). THE OWNER
ASKED whether the relief's shadows are fixed: a cast-only blink (switch 16384, the relief out of the shadow map alone) measures
it inside one login, at the walker (the star 74° up) and at a low-sun stand (8°, `sun_stand_search`, agent 18 on slot 9).
MEASURED (client with all three cures, pairs inside one login, same-phase noise beside): THE RELIEF'S WHOLE EFFECT AT THE WALKER
1.01 levels, 1.1 % of the pixels over 8 (noise 0.19) — the 4.24 levels / 15 % read before the shadow pass's sink were mostly that
defect (the unsunk ground shading the dips: a dark speckle); ITS CAST SHADOW nothing over the noise at the walker (0.18 against
0.17, the star 74° up) and at a sunlit plain with the star 12° up and to the side (agent 20, eye 2 m over the soil, relief ~2 cm:
0.08 against 0.05; the whole relief there 0.10 against 0.08, the contact march 0.09 against 0.07) — the relief's centimetres cast
below the shadow map's texel and the contact march's defaults. The grain's shade at the low sun is the textures' normal maps.
SEEN WITH IT at the 12° stand, in every state: dark honeycomb patches over the soil (the textures; which scale is open).
- 2026-11-04 (later) — THE HONEYCOMB AT A LOW SUN (B187's stand, agent 20, the star 12° up): dark and light patches in the hex
cells over the soil, in every relief and shadow state and on a uniform grey paint — so the LIGHT, not the colour. CAUSE (read
from `built20/ground_materials.json`, R0's `lean`, each scan's mean slope): the normal maps carry their scan's mean tilt —
`soil_weathered` 0.10/−0.10 (5.7°), `snow` −0.16/0.16 (12.6°), `soil_developed` 0.045/−0.012, `basalt` −0.029 — and each hex
tap turns its texture by its own angle, so every hex leans another way; under a 12° star a 5.7° lean swings the direct light
nearly threefold (high sun: a few per cent). A scan's mean tilt is its camera's, never the ground's (the drawn ground's
normal is the mean): the cure is at the import (each scan's mean slope taken off its normals and its height's plane), a new
library; owed the owner's word. THE TEXTURES' OWN SHADOW (B187) built (`self_shadow`, the design §15); its first march (equal
steps) found no shadow — the geometric march measured next.
- 2026-11-04 (later) — THE TEXTURES' OWN SHADOW MEASURED (B187, `client-self2`, geometric steps): at the 12° stand it shades a
band beyond the crease where the star grazes the ground under ~8° — small grain shadows inside the lit patches (0.21 levels
against 0.11, 0.3 % of the pixels over 8); on the near soil at 12° and at the walker (74°) nothing over the noise. PRICED inside
one login (blink 32768, the ground pass folded on its period): +2.39 ms at the 12° stand, +2.89 ms at the walker — the march
runs wherever its longest possible shadow passes a pixel, though the field there never rises as steeply as the star. A slope
bound (each mip's steepest slope recorded at the import, the march only where it can pass the star's elevation) and the
honeycomb's cure (the scans' mean tilt off) both change the import: owed the owner's word.
- 2026-11-04 (later) — B188's LIBRARY BUILT (`built21/`, the same manifest): each scan's mean slope taken off its normals before
any chain (`vd_surface_import::normal::untilt`; R0's refit reads what is left — at most 0.016 on sandstone against 0.089 taken
off, `snow` 12.6° → 0.2°, `soil_weathered` 5.7° → 0.2°; the metres within 2 %) and each mip's steepest slope recorded
(`Relief::steep_mips`, the one a 255th of the texels pass: 0.6–4.7 at mip 0, falling mip by mip). THE HONEYCOMB IS GONE at the
12° stand (built20 → built21 3.60 levels, 10 % of the pixels over 8; the patches now continuous soil); at the walker 0.45 levels.
The march's slope bound read at the reconstruction's sharper mip skipped almost nothing (+2.58 ms at 12°, +3.78 at the walker);
read at the pixel's own footprint — priced next.
- 2026-11-04 (later) — B189: the bound read at the pixel's own footprint priced +2.55 ms at the 12° stand and +3.46 ms at the walker
(it skips little: the walker's rock slopes stand 30–50° under the star); the owner: THE TEXTURES' OWN SHADOW ON BY DEFAULT;
`built21/` the library from now on (the window's `VD_GROUND_LIBRARY`); one local commit. OPEN: a cheaper march (the owner's
word when due); the R3 gates; the contact march's band at the capture's ruler ball (a capture-only object; registered).
- 2026-11-06 — B190 STARTED: THE POINT LAWS' BENCH (`crates/bins/examples/surface_bench.rs`; the 128 m tiles solved and
finished as the shard does, a 2 × 2 block of 16 m tiles under the standing-water rule, at a tile, a node or a direction). FIRST
READINGS on the home planet: the 12° soil plain (node 7698409) — no threshold links, the node laws' soil 3.9–6.0 m; the walker's
folded belt — 42 % of the 16 m cells with a link at the solve's repose bound (tan 35°), the node laws' soil 0–0.27 m. FOUND:
(1) the design's WETNESS RANK WITHIN THE NODE draws node squares (a step at the node border on the plain): S5's rank must come
from a window that moves smoothly, never the node — a design defect; (2) the 16 m carve runs STRAIGHT PARALLEL CHANNELS along a
grid column on the near-flat plain (a grid lean at the 16 m level, B58's kind) — registered; (3) the narrower rivers' share
marks a rill in 15 % of the plain's cells, nearly all under an eighth of a cell (under 2 m wide), 0.2 % at 2–8 m, none a cell
wide — alluvium waits for the bankfull and belt-width laws (the sources being read). The outcrop rule (C14) needs the cover's
thickness a node (the ground design's ask A6): a generator change, the owner's word owed.
- 2026-11-06 — THE POINT LAWS' SOURCES READ (`docs/investigation/2026-11-05/point_laws_sources.md`; items 1–4 and 8 at source):
NO PUBLISHED LAW gives the bare-rock share by the erosion rate (DiBiase 2012 and Heimsath 2012 give data; a fit is not a law);
THE ONE PUBLISHED FORM is DiBiase et al. 2023 Eq. 4 — the share a linear ramp in the HILLSLOPE'S MEAN ANGLE from 35° to the
rock's own critical angle (49–57° by its fracture density, Neely 2019), so on today's 16 m ground (held at tan 35°, B97) it is
nought everywhere: a lawful bare-rock share needs rock that stands steeper than soil (the cliff law). L1a's node law ("the
patchy band ends at 2·P₀") is CONTRADICTED by every dataset read (soil on 30–50 % of San Gabriel slopes at ~13× the soil
production's maximum) — it is what draws the belts bare today. Parker 2007's bankfull geometry and Williams 1986's belt width
(B_m = 4.3·W^1.12) confirmed; BIOME1's table (secondary); Klein 2015's height law per centimetre, not millimetre. The owner's
word owed on the bare rock's road.
- 2026-11-06 — B191's SOURCES READ (`docs/investigation/2026-11-06/cliff_law_sources.md`): Culmann's critical height confirmed
(Schmidt & Montgomery 1995 via Schmidt's 1994 thesis; g explicit; interbedded beds read the WEAKEST bed's c and φ). NO LAW turns
intact strength into the rock mass's (the fracture state is the missing law: GSI, joint spacing, weathering are field
observations); the lawful form is the law with ROCK-MASS c AND φ BACK-CALCULATED FROM EARTH'S LANDSCAPES per class (sedimentary
interbeds 60–150 kPa / 17–21°, young clastics 3–60 kPa / 24–44°, a weathered face 7 kPa / 39°, granitoid ~36–207 kPa at 35° by
its fracturing); NONE FOUND for basalt, limestone, marble, gneiss, quartzite, salt. CONSEQUENCE: φ_mass under 35°, so rock stands
steeper than soil only on slopes under ~190–430 m of relief and TALLER SLOPES LIE UNDER 35° (deep-seated landsliding, the limit
to relief) — the law moves the world both ways. The owner's word owed on the calibrations.
- 2026-11-06 — THE CLIFF LAW ON THE BENCH (B192; `vd_terrain::fine::refine::CliffLaw`, `solve_l2_cliff` — BENCH ONLY, the game's
solve byte for byte through `None`; `surface_bench --cliff`). The law in the slope's tangent (roots only), each height's tangent
by bisection into a table; its tests read Schmidt & Montgomery's worked heights back (Santa Cruz 190 m at 35°, 17 m vertical;
Chuckanut 433 m at 35°; a third of the gravity, three times the height). Each point is bounded by ITS HILLSLOPE'S height: from
its crest down to its foot, the first point the river law grades at 35° or gentler. AT THE WALKER'S FOLDED BELT (16 km square,
relief 1 786 m): links over 35° 17.7 % today → 28.9 % (Santa Cruz 60 kPa, 20°, 20 kN/m³) → 45.3 % (Chuckanut 150 kPa, 21°,
25 kN/m³); over 45° 1.2 → 9.0 → 24.6 %; sharper ridges, deeper gullies, rock bands on the slopes; a few small crest spires to
check against B97's needles. THE LIMIT TO RELIEF DOES NOT SHOW AT 16 m: the 16 m level adds only the law's detail finer than
128 m to the drawn 128 m ground (B96, B179 Q4), so its hillslopes are short; the tall slopes are the 128 m level's, still held
at tan 35° — the cliff law there is its own step. The bare share by DiBiase 2023's ramp not yet read (the views' grey is the
ground over 35°).
- 2026-11-06 — B192's MISSING ROCKS read (`docs/investigation/2026-11-06/cliff_law_missing_rocks.md`; many full texts blocked,
each marked): GRANITE/DIORITE one envelope (Wang, Liu & Sun 2021, Remote Sensing 13:938 — Culmann on 235 rockfall scars in
southern Tibet: c 28–270 kPa, φ 23°, over short 40–130 m scars, not whole hillslopes); massive granite only a bound (El Capitan
needs c ≥ 2.5–3.4 MPa at φ 30°); LIMESTONE one slope (Lefkada, c 50–75 kPa at φ 35–45°, an upper limit) and shallow slides
(c 6 kPa, φ 53°: no relief limit); GNEISS/SCHIST only earthquake inversions (c 10–35 kPa, φ 20–45°, abstract); BASALT on Mars
only (c 1.6 MPa, φ 22°); MARBLE, QUARTZITE none; ROCK SALT none (its slopes are creep's and dissolution's — the cliff law may be
the wrong law for it). Fracturing and weathering spread one rock wider than the gaps between rocks. A lead for hard walls: a
tension limit from the tensile strength and Poisson's ratio (two abstracts; the equation not read). The layered-rock law (B193)
is the cliffs' road; Culmann's bench stays for jointed massive rock.
- 2026-11-06 — THE LAYERED CLIFFS ON THE BENCH (B194; `vd_terrain::fine::refine::BedLaw`, `solve_l2_cliff`'s `beds` — BENCH
ONLY; `surface_bench --beds`; the flat shelf's plateau edge, node 5103739). Each 16 m point erodes as the bed at its height
(`(T_shale/T)²`); a face stands by Perne's test where the soft bed's slope reaches the contact within a link, up to the hard
bed's top. MEASURED: (1) the seed's hard/soft draw as the test made a "hard" limestone over a "soft" limestone a face — 54.5 %
of links over 35°; (2) a face raised to "its" bed's top let the next point read the bed above and climb again — faces stacked
into tall conical spikes (B97's needles), relief 2 711 → 2 902 m; (3) with the face from the contact only: links over 35°
19.7 → 22.3 %, over 63° 0.05 → 3.8 %, relief 2 736 m — but the walls break into ROWS OF PINNACLES, not cliff bands: the steady
form decides each point along its own drainage path, while a cliff is a line along the contour where the hard bed's base
outcrops. The debris kept (faces buried at the threshold) reads as today's ground (links over 35° 17.2 %). The owner's word owed.
- 2026-11-06 — THE CONTOUR BANDS ON THE BENCH (B195; `surface_bench --beds`, `contour_bands`; `BedLaw::layer`): each hard bed
Perne's test finds undercut (on the ground's own slope there) drawn as one vertical step along its middle contour on the
solved raster of the beds' ground. MEASURED at the shelf plateau's edge: 190 019 cells (18 %) in undercut hard beds, the net
volume moved −8.4 Mm³ (≈ 3 cm over the square: kept); links over 63° 1.3 % (the walls), over 35° 15.1 %. SEEN: CONTINUOUS
CLIFF BANDS ~138 m tall (one bed) along the contours, benches above and below — the stair-step caprock look, no pinnacles.
STILL ARTIFICIAL: the benches dead flat (every cell of the band to its bed's base or top), the walls' top edges zigzag on the
16 m grid, no talus at the feet (the cleared extreme). The owner's look owed.
- 2026-11-06 — B196: the contour bands judged NOT BELIEVABLE by the owner ("rethink"). The cliffs' look needs form at 1–10 m that
the 16 m height field cannot hold; the roads (the 1 m volume carving by law, law-placed rock-face assets over a volume carve,
or cliffs parked while the other point laws go on) put to the owner.
- 2026-11-06 — THE SIDE COMPARISON (B197; the owner: "side comparisons before making a final decision"; `surface_bench --beds
--carve`): a 2.5 km window at 1 m over the shelf plateau's first undercut band — today's ground, the 16 m contour bands, and a
1 m CARVE PROTOTYPE (each hard bed cut at ONE face line, its thin layers set back block by block on joint sets spaced by
their own thickness up to the toppling limit, a layer standing only on the one under it, talus at the walls' feet). FIRST the
prototype gave each thin layer its own contour — rubble terraces over the whole slope, no wall; with the one face line: a
banded wall of ledges and set-back blocks (14.4 % of the window's columns over half a metre from the bands, mean 3.6 m).
PROTOTYPE KNOBS, no law yet: the layers' thicknesses (2–20 m, log-uniform), the talus' height (a quarter of the wall's); the
joints along the window's axes (rectangular blocks); the bench renderer flat grey. The owner's decision owed.
- 2026-11-06 — B198's DESIGN (`docs/investigation/2026-11-06/cliff_carve_design.md` rev 1) REVIEWED: the rules (7 blocking — Perne
on the wrong slope and past its validity, the per-bed K at both levels, no form per rung, joints impossible as planned on a
sphere, waterless bodies, an unnamed floor, a talus wider than a chunk) and the code (3 blocking — five doors plus the card,
every ladder bound assumes the terrace's bounded pull, the face moving at every rung: decide it once in the 16 m solve and ship
it with the tile, an SL6 ask and `L2_VERSION`; and: the extractor staircases a vertical face, the stand lifts a body 138 m at
a face's foot, the card holds no field). DEFECT REGISTERED: the bench-only `BedLaw`, `hillslope_bounds` and the `beds` arm of
`steady` in `vd-terrain` carry no tests of their own (HR5) — tests or removal before any commit. Revision 2 owed.
- 2026-11-06 — B198's Q2 READ (`bed_thickness_sources.md`): platform beds exponential (mean ~0.5 m), mechanical layers ~0.8 m on
the shelf (an Earth ratio), joints saturating ~1 m apart in thick layers (Ji 2023, a law on the tensile strength and g) — 73 % of
the layers under the 1 m cell: the volume carries faces, ledges and larger scars; the fine banding is the textures' and the
relief's. With both reviews, the carve's honest scope is several weeks (the owner's word owed on the road).
- 2026-11-06 — B200 ("Do the side comparisons with proper build"): THE CARVE'S DESIGN REVISION 2 written (`cliff_carve_design.md`
§R): the face decided once in the 16 m solve (per-bed K at both levels; Perne on the under bed's own graded slope, Culmann past
the hold; none on a waterless body by construction) and written as each 16 m cell's SIGNED DISTANCE to the face line (the
bed's middle contour) and its face bed — one field across tile edges by the corner rule — crossing with the tile (SL6 ask);
every host draws the step from it at every rung (rung 0 the step, each coarser rung the cell's share behind the line: rule M,
no pop, no slide); the cell reads the horizontal distance (no staircase); the talus column-local from the distance; the thin
layers and joints the textures' and the relief's; the terrace retired. ESTIMATE 4–6 weeks to the side comparisons; six
questions to the owner (§R.8).
- 2026-11-06 — B203's R-0 BUILT (uncommitted): `strata::Province::erodibility_q8` the layered stack's harmonic mean (the flat
shelf 92 → 86, the crystalline basement 23 → 21; its test states both), read by the macro solve, the craters and the node
laws (their tests green); GENERATOR_VERSION 29 (its entry names the carve's slices to follow), ARTIFACT_KEY_GENERATION 30 — every
8 km world solves again at its first boot (~1 h the home planet); THE HOME ARTIFACT PIN goes red until re-recorded at the world
move (registered). The bench-only bed code's own test written (`a_bed_law_reads_each_beds_rock_and_its_bounds`).
- 2026-11-06 — B202's FINE SOLVES BY BED (uncommitted): `refine::BedLaw` for every province (`erodibility_at`, `layer`, `bed_at`
by province; its test); the 128 m solve (`l1::Domain::beds`, `node_province`; `round_slopes` and `steady_pass` read each point's
bed at its last height) and the 16 m solve (`solve_l2_with` → `solve_l2_cliff` with the beds, each point's province by its
node; faces buried) erode each point as its own bed; FINE_VERSION 16, L2_VERSION 8. MEASURED at the shelf plateau's edge (the
bench's stored world still generator 28's macro): the window's relief 2 711 → 2 458 m, links over 35° 19.7 → 18.9 %. FOUND
for the owner: with the thin layers' laws (~0.8 m layers, ~1 m joints, under the 1 m cell) the lawful carve draws SMOOTH
vertical walls along the contour (the 16 m bands' form at 1 m, no zigzag, with talus); the prototype's ledges came from its
placeholder 2–20 m layers — the volume's own scale holds no lawful ledge.
- 2026-11-07 — R-1's BENCH OF THE PROPER BUILD'S GEOMETRY (`surface_bench --beds --faces`, the design §R.9): the column of §R drawn
at 1 m beside today on four stands. MEASURED: 94.6 % of the layered land lowers under 0.1 mm/yr, so by Glade's calibration the
faces stand mostly bare (walls 81–103 m over 35–57 m of talus); only fast plateau edges (0.5 % over 1.5 mm/yr) bury them whole.
SEEN: stepped tablelands, every wall 138 m (the beds' one thickness), a ledge at each face bed's base, faces ending sideways in
16 m sawtooth walls, thin towers on narrow ridges, faces in basement and folded-belt nodes. Four design defects found (§R.9: the
one-δ talus where two reaches meet, no law for the face's sideways end, one bed thickness, Perne read outside flat-lying rock);
a lawful cure for the ends (each hard bed at Perne's own slope, a wall only past Culmann's angle) written, not benched. THE
OWNER'S LOOK at the pairs before R-1's port (B198's condition).
- 2026-11-07 — B205's BENCH (the design §R.10): by Perne's law a hard bed stands at 46–60°, not vertical. Redrawn at 1 m about its
contour it adds volume on ridges (teeth) — refused; held IN THE 16 m SOLVE (`refine::BedLaw::hard_hold`, bench only, the game path
untouched) the drainage carves rock escarpments with buttresses and gullies — no sawtooth, towers or ledges, nothing to cross.
Cells past 55°: today ≤ 0.1 %, held at Perne 0.4–8.8 %, under Culmann (Chuckanut, marked) 0.1–0.3 %. The pairs sent; the
owner's choice owed.
- 2026-11-07 — B206 ("16 m, Perne under Culmann") BUILT (uncommitted; the design §R.11): the 16 m solve holds each hard bed over a
soft one in a flat-lying stack at Perne's slope under the rock mass's critical slope (Chuckanut's envelope on the body's gravity,
MARKED); the 1 m wall design retired; L2_VERSION 9; the game's solve reproduces the benched pick on stand 168007 (27.7 / 4.9 /
0.3 % past 35° / 45° / 55°), four tiles 20 s. Owed (D-TERRAIN-14): the window's look, the world move with the pins, the levels'
suites (the owner's word).
- 2026-11-07 — THE MOUNTAINS FOR THE OWNER'S LOOK (the owner: "Show me more screens with mountains"; `surface_bench WORLD node:N
OUT --beds --mountains`: a 3 × 3 node square, 25 km, today over the game's 16 m ground, four eyes, cast shadows): eight stands —
five folded-belt and basement peaks (6.2 / 4.8 / 4.5 / 3.9 / 3.4 km: nodes 5121968, 4862131, 4731088, 8791739, 22095) and three
layered ones (1272, 168007, 3297085). SEEN: the new law changes the folded peaks little (B206 holds only flat-lying beds; B202's
per-bed K moves most kilometres by over 5 m); every slope carries the same dense comb of parallel gullies; the square's edge
shows as a cut at the right of some obliques (the bench's window, not the world). The owner's word owed.
- 2026-11-07 — B207 ("Do 1 and 2 if it will not remove believability and will bring cliffs in"): two researches
(`2026-11-07/rock_mass_strength_sources.md`, `2026-11-07/glacial_fine_sources.md`) and the bench (`refine::BedLaw::rock_by_kind`,
`refine::IceField`, `l2::IceNodes`, all BENCH ONLY). (1) THE ROCK FAMILIES (Culmann on Earth's landscape envelopes: weak shale
60 kPa/20°, sedimentary 150/21°, crystalline 270/23°): first as a hold per link at the hillslope's relief — SPIKES hundreds of
metres tall (needles over 50 m 28–121 a stand: under the rock's vertical height the cap is unbounded); cured by reading Culmann as
the bound on the WHOLE slope from its foot (a run `L` holds at most the `H` with `H/tan β_c(H) = L`): needles over 50 m 0, cells
past 55° 0.2 → 5.4 %, past 65° 0 → 1.2 % at stand 8791739 — rugged crags in the gullies, no big walls. (2) THE GLACIERS (Egholm's
balance on each point's line, the flux down the fine tree, Bahr's width, the plastic sheet, the warm-bed rule, the swath, the steady
glacial slope, hanging tributaries): at today's line nearly nothing (the macro world holds ice on 0.09 % of its land); at the glacial
maximum's (Porter 2001, 4.7 K) the bench FIRST read the balance on the bed (a deepened trough ablated its own glacier — cured: the
ice surface); then the change is the drainage lines shifted a cell or two, no U-shaped trough — most high ice cold-based by the
macro's conduction rule, and on hard rock the glacial slope barely gentler than the river's.
- 2026-11-07 — B208's TEETH (the rock law's 20–50 m crest spires): single points over all eight neighbours, on crests, never at
node or tile seams. A free-standing pillar bound (the rock mass's unconfined strength over its weight, `2c·cos φ/((1 − sin φ)γ)`:
8.6 / 17.5 / 31 m by family) barely moved them (264 → 220) — MEASURED the cause: the rock solve NEVER CONVERGES (every tile at the
180-pass bound; hundreds of points over all neighbours by 20 m mid-oscillation, up to ~1 km in a buffer). The per-link cap reads the
hillslope's relief, a short slope may stand vertical, it rises, the next pass sees it tall and lowers it; the whole-slope bound read
toward one foot leaves crest points over neighbours that drain to the other side. The relief read once on the drawn ground: 827
teeth; the tallest relief kept over the passes: 133 teeth and the steepness back near today's (0.7 % past 55°), still unsettled.
The point-wise cap is the wrong form for rock; the owner's word owed on the next form. The glaciers' laws researched beside
(`2026-11-07/glacial_temperate_sources.md`, the bed's temperature, the rock under ice, the epoch's history, troughs at 128 m).
- 2026-11-07 — B209's RESEARCH (`2026-11-07/hylands_port_sources.md`): HyLands fails a cell with chance `H/H_c` (Culmann) per
`1 − exp(−dt/t_LS)`, cuts the slide to a cone through its toe, runs the debris out; its calibration (15 kPa, φ 38°) makes the
hillslopes' MODE tan φ and no cliffs (Campforts et al. 2022); its mean state depends on `t_LS` and the cell. THE DETERMINISTIC FORM:
its certain-failure boundary read between ANY two points, `z(p) ≤ min_q [z(q) + R(d(p,q))]` (the bench's `rise_over`), only
lowers and reaches its fixed point in one sweep (no point reads its own relief: no feedback); a base slope `(3β_c + φ)/4` the
agent's own construction, unpublished. THE CALIBRATION is the owner's: HyLands' 15 kPa/38° (vertical to 4.6 m) or the rock
families' 60–270 kPa/20–23° (vertical to 17–62 m). — B208's GLACIERS AT 128 m (`l1::GlacialField`, `solve_l1_glacial`, bench
only: five states, the firn tracer, the sliding heat, the swath, the epoch's slope, the hanging tributaries): the first run is
BROKEN — walls and spikes a kilometre tall (cells past 80° 0 → 3.6 % at stand 8791739): tributaries hung by the whole plastic
sheet (600 m+ over long glaciers), cold-ice points held at the hold all epoch, the nodes' fitted rises steepening around the
deepened floors. To cure on the bench.
- 2026-11-07 — B209/B210 BENCHED: THE ROCK ENVELOPE (`refine::rock_envelope`: HyLands' certain-failure boundary between any two
points as the lower envelope of twelve tangent lines to the family's rise curve, one multi-source walk each, every 8 passes and at
the end; the link's hold the failure cycle's mean `(3β_c + φ)/4` at the hillslope's relief on the drawn ground, read once) — at
stand 8791739 cells past 45° / 55° / 65° 15.6 / 4.5 / 0.85 % (today 8.4 / 0.17 / 0), teeth over 20 m 264 → 110 (≤ 40 m: under
the envelope a crystalline face of 40 m over 16 m is lawful). FOUND: TODAY'S 16 m SOLVE ALSO RUNS TO ITS 180-PASS BOUND on every
tile of the mountain squares (its 5 m settle law never holds there) — a registered finding of the baseline, not the rock law's.
THE GLACIERS AT 128 m: Nye's thickness (the macro's lesser-of) and only TRIBUTARY CHANNELS hung on the trunk's ice (every hillside
point beside a swath had been lifted by the ice's thickness: a vertical step along every trough) — rerun owed.
- 2026-11-07 — THE GLACIERS AT 128 m, RERUN: still walls a kilometre tall; the change against the plain run MEASURED −3.5 to +3.6 km
(median −281 m) — whole glaciated regions lowered by kilometres and the ridges between them raised as much. THE CAUSE IS THE
SETUP: the 128 m solve keeps each 8 km node's mean at the macro row, and the macro world was carved with today's climate (almost
no glaciers); the glacial floors run nearly flat from their outlets and the fit lifts the rest to keep every node's mean. The note
foresaw it (`glacial_temperate_sources.md` §4.3: the macro reads the same states for the convergence gate). THE GLACIAL PATH IS
THEREFORE A WORLD CHANGE FIRST: the 8 km solve under the five states (a generator change, every first solve again, the pins),
then the 128 m level on it. The 16 m glacial arm (`refine::glaciers`) is superseded (the 16 m composition keeps only the law's
detail finer than 128 m, so a trough cut there is filtered out).
- 2026-11-07 — B211 THE ROCK LAW ADOPTED INTO THE 16 m SOLVE (uncommitted): `l2::solve_l2_with` sets `BedLaw::rock_by_kind` — each
link held at its rock family's failure-cycle slope `(3β_c + φ)/4` for its hillslope's relief on the drawn ground, every point under
its family's envelope (`refine::rock_envelope`, every 8 passes and at the end); L2_VERSION 10; the superseded experiments removed
(the per-link relief cap, the rise toward one foot, the pillar, the 16 m glacier arm `refine::glaciers` and `l2::IceNodes`); tests
`the_mean_angle_is_the_bisector`, `the_failure_cycle_lies_between_its_plane_and_culmann`, `the_envelope_lines_follow_the_rise`,
`the_envelope_lowers_a_spike_to_its_rocks_rise`, `a_bed_reads_its_rock_family_and_its_cycle_hold`; clippy clean. On the eight
stands: cells past 55° 3.8–8.1 % (today ≤ 0.5), past 65° 0.5–1.1 %, single points over all neighbours by 20 m 110–290 a 25 km
square, over 50 m 0–15. The window's look needs the world move (B203's 8 km re-solve, the pins: the owner's word).
- 2026-11-07 — B212 ("lets finalize the law, then you render all with the textures and I judge the final look"): THE ROCK LAW
FINALIZED. MEASURED at stand 8791739 (a per-pass trace of the 128 m cells' means, bench only): TODAY'S 16 m solve has no cycle, a
slow tail — at pass 180 the means still move ~9 m a pass, ~1 700 receivers change a pass, ~46 000 points move over 1 m (the
settle law's 1 m never holds in mountains; registered). THE ROCK LAW read every eight passes was a LIMIT CYCLE: each sweep cut
60–600 m at the means (20 000 points over 10 m, the crests) and the passes between rebuilt it; a ceiling between sweeps and the
sweep iterated to its own fixed point (a weak bed lowered is a stronger bed's lower foot: 17 rounds) did not end it — the cuts
follow the valleys the passes keep moving. NOW the envelope is read ONCE on the settled ground, in rounds with the families
weakest first (one round exact: a point a stronger family lowers never tightens a weaker one's bound; the second confirms), a
family's later walks started only from the points lowered since it last read (no other reach changed); the passes settle as
today's (~9 m a pass at 180), and a tile costs 18.3 s against today's 9.3 s (43 s with full rounds, ~120 s every eight passes).
Test `a_weak_bed_lowered_is_a_strong_beds_foot_in_one_round`. THE EIGHT STANDS AGAIN: cells past 55° 4.7–8.3 % (every eight
passes 3.8–8.1), past 65° 0.49–1.17 % (0.48–1.07), single points over all neighbours by 20 m 105–347 (110–290), by 50 m 0–12
(0–15) — the same look. NEXT the world move (generator 29, artifact key 30) on slot 8 and the textured look at the eight stands.
- 2026-11-08 — B212's WORLD MOVE AND WINDOW LOOK: the home planet solved again on slot 8 (generator 29, 1 h 50 min beside two far
planets' first solves), `home29.art` taken out of the store; the eight mountain stands' eyes (2 m and 120 m downhill of the
steepest kilometre, the crag eyes of `surface_bench --pose`) captured in the window's drawing (the reconstruction at 0.67, the
one geometry pass, ground library built21, clouds off). SEVEN LIT (star 9–75° up); 3297085 at night (−28°), not captured.
MEASURED: THE BENCH'S GROUND IS NOT THE GAME'S — the eyes stood −724 … +411 m off the ground the client draws (its `altitude_m`
over the field it builds on, the 16 m book where landed: 5121968 −105, 4731088 +411, 4862131 +37, 1272 +28, 22095 −724, 168007
−46, 8791739 −217 m at the 2 m eye; the 2 m and 120 m readings agree within 0.6 m once the tiles landed); no axis swap or flip of
the raster explains it. The bench builds its 128 m tiles under `OutletRule::Today` without lake levels and its 16 m tiles under
`StandingWater`; the game under `Deltas` with the stored lake levels at both — the cause OPEN (a lake surface explains a raised
reading, not 4731088's 409 m lower ground), so B211/B212's bench census reads the bench's ground, not necessarily the game's.
The eyes moved by the client's own reading (the look held to 12° up) and captured again: 14 frames shown (22095's 2 m eye 0.85 m
under, its reading taken before its tiles landed). Found beside: THE CLOUDS QUIT ON THE MSAA PATH (the capture's reference
default, `VD_TEMPORAL=0`: the march binds the depth prepass single-sampled; DEFERRED's clouds entry); a FRESH WORLD'S FINE TILES at
a new stand take 10–20 min with the far planets' solves beside (5 threads, ~60 s a tile); far pieces past the ask edge stay on the
rows (B125's open item; the capture waits on a steady count); a square seam with a straight cast shadow in front of the 2 m eye at
4731088 (cause not read). The home store 19.3 → 23.6 GB in the session; the cluster brought down for the disk (12 GB free).
OWED: the owner's judgement of the look (the pivot or the glacial road); the bench–game ground gap's cause.
- 2026-11-08 — B213's TRY (the owner's NatureManufacture packs, outside git: `voxeldust-assets/nm/`): the 16 hill and mountain
stamps (Gaia's 4 096² floats after a 193-byte .NET header) to 1 024² 16-bit, the six background mountains (4 000 triangles,
~1 km × 100–250 m in the pack's units) to `.glb` by Blender; client-only behind `VD_STAMPS` (`vd_client::stamps`: a stamp per
8 km node, cos² windows two nodes wide, the hash's pick and turn, the 3 × 3 rows' range its height, blended over the rows'
own surface by the range over 300–900 m) and `VD_MOUNTAIN_MESHES` (`client-render::try_assets`: a mesh per node of range
≥ 300 m within five nodes, its height the range, its base the lowest row). THE MESHES (13 frames): from afar a sculpted alpine
look (4862131); near they do not fit the solved ground — the 16 m ground stands hundreds of metres off the rows they stand on,
so they float as sheets with their edges in view (8791739, 1272, 5121968), shade the ground under them, or sink out of sight
(4731088, 22095); Bevy 0.20 serves a glTF material as `GltfMaterial` (the try makes the standard one). THE STAMPS: the stamped
surface stood 130–1 070 m over the eyes (the stamps know none of the law's valleys); the eyes moved by the client's reading;
the one frame drawn (5121968) shows VERTICAL NEEDLES — columns whose stamp falls back to the law's ground where the client
holds no macro row of the stamp's 3 × 3 or 4 × 4 stencil (the rows come in tiles); the cure designed, not built (the whole
pyramid level where a row is missing). THE DISK FILLED during the stamps' pass (the far planets' first solves writing, the
packs' download copies in the Trash, the build folder 52 GB): the cluster brought down; the try stopped for the owner's word. FINISHED
after the owner freed the debug builds and three old ground libraries (48 GB free): the needles' cause was NOT the missing rows
(counted: every cell stamped, none on the law's ground) but the CHUNKS' OWN FIELD — `ArtifactCache::with_fine` built its fine
field apart from `field_at_rung`, so the pieces were the law's ground inside the stamped spans; now both take one wrap
(`ArtifactCache::stamped`; the coarser level where a held row is missing). THE STAMPS (13 frames, the eyes on the stamped
ground): the sculpted eroded mountain reads well at 5121968; elsewhere broad smooth hills and plains (the stamp's 16 m pixels
over 16 km), the law's rock detail and gorges gone (168007, 8791739, 1272). The home store reopened after the disk-full stop
(redb's recovery, ~1 min). Sheets today | meshes | stamps at both eyes sent; the owner's judgement owed.
- 2026-11-08 — B214's BENCH TRY (the asset as part of the one ground): the six meshes rasterised by Blender to 512² height
forms (`voxeldust-assets/nm/forms/`); a bench-only UPLIFT FORM in the 128 m solve (`fine::l1::UpliftForm`, `solve_l1_form`:
each point's rise times `exp(γ·Σ w·share·(form − mean))`, the forms placed per node as the stamps were, the node means held);
`surface_bench --form DIR --gamma G --compare-rocks DIR`. MEASURED at 5121968 and 168007 (γ 3) and 5121968 (γ 6): lawful and
seamless, but the asset's massif does NOT survive — the steady state rebuilds its own drainage over any rise pattern, only the
divides move (the peak 6 224 → 6 036 / 6 028 m, crags 1 190 → 1 072 / 705 cells past 55°); the look stays the law's. The
asset's shape keeps only where the law does not reach the steady state: as the START of a TRANSIENT erosion over the
landscape's time (a new solver mode), or added after the 128 m solve as the 16 m level's start (the 16 m law then drains it). OPTION 1
BUILT ON THE BENCH (the owner: "Try 1 please, we need to check visuals"): `fine::l1::TransientForm`, `solve_l1_transient` — the
start is today's steady 128 m ground blended toward the 8 km surface plus the asset's centred form times THE LAW'S OWN RELIEF
there (each node's steady range, between nodes by the rises' weights), by the mountain share; then the joint law in implicit
steps (`solve::joint_root`, Braun & Willett's order, 10 kyr), the same discharge, beds and rises, slopes under the repose
(today's steady ground the steps' fixed point); `surface_bench --form DIR --years Y`. MEASURED (0 / 0.3 / 1 / 3 Myr): at
5121968 (fast rise) THE MASSIF SURVIVES — its skeleton (a great valley, radiating spurs) kept while the law cuts its valleys,
peak 6 533 → 6 634 → 6 422 → 6 020 m, crags 1 676 → 741 cells past 55° (today 1 190); at 168007 (slow rise) the law barely
acts in 3 Myr and the asset stays raw, smoother than today's gorges — the erosion's time should be the LANDSCAPE'S OWN TIME
(B45/B46: since the ground was last raised), so sculpted massifs stand in young active ranges and old ground keeps the law's
own forms. A run ~2–5 min at a stand (the transient's steps on 25 tiles). IN THE GAME
(the owner: "Please prepare the window with the assets (height map) in the game and all latest developments"): the shard's
`VD_TRY_FORMS` (`vd_bins::asset_forms`, `fine_source::solve_game`; off by default) solves the 128 m tiles with option 1 (a
million years, `VD_TRY_FORMS_YEARS`; 50 kyr steps, `VD_TRY_FORMS_STEP`), the lakes' spill search left on the steady solve, the
16 m tiles from them as ever; the try's tiles under their own input word (`asset_forms::salt`), the window's client on a fresh
disk cache. MEASURED: a 128 m tile 40–90 s under load (first ~6 min a tile: the placement read the world's digest — all 8.8 M
rows — at every point; now once a tile). The window prepared at stand 5121968 (account 1000, 500 m over today's 120 m eye).
- 2026-11-08 — THE WINDOW'S LOOK AT B214's TRY (the owner: "Mountains looks amazing!"), with two findings: the far rungs' strict
line (B125: the far ring reads 128 m tiles no shard has solved, so it stands on the 8 km rows until they land) and almost no
clouds (the climate's cover, C1/B173). B215: steps 1–4 with visual comparisons each (the erosion's time, the far view, more
forms per family, the transient's speed), then the textures and AAA blending, then the detailed assets.
- 2026-11-08 — B215 STEP 1, THE EROSION'S TIME. The landscape's time (`solve::erosion_starts`) read 1.4–2.6 Gyr at the mountain
stands — CORRECTED: that is the plate's raise (the function takes the EARLIER of the plate's raise and the belt's window, right
for the 8 km solve's erosion, wrong as the mountains' age); every mountain stand stands on a belt STILL CONVERGING today (windows
10–89 Myr, the influx today 50–100 % of its opening; a slowing collision's τ is 45 Myr). The owner chose "Last uplift pulse"
(B216). RESEARCHED (Garzione et al. 2017, Wang et al. 2012, Molnar & Garzione 2007, Beck et al. 2015; no published law ties the
rate to the shortening): km-scale pulses recur ~15 Myr apart at one place, each lifts a region 200–400 km across. BUILT ON THE
BENCH (`surface_bench --pulse`): a belt's pulses a Poisson process over its window at 1/15 Myr at the opening influx, falling
with the influx; one exponential draw per region of 32 nodes (262 km); the time back to the last pulse, or the window's opening
if none; off every belt the landscape's own time. The transient now reads EACH POINT'S OWN TIME (`fine::l1::TransientForm.at`
gives `(share, form, years)`; the steps run to the tile's longest time, a point keeps the ground at its own; the steps grow by a
quarter of the time run, `TRANSIENT_STEP_GROWTH`, so 1.4 Gyr costs ~45 steps). THE LAW'S TIMES at the eight stands: 5121968
10.0 Myr (no pulse since its collision opened), 4731088 10.0, 4862131 0.98, 1272 32.0, 22095 25.3, 168007 1 439 (off every
belt), 3297085 0.02, 8791739 7.1 Myr. PICTURES (today | 1 Myr | the law; ~200 s a stand): 5121968 keeps the massif (as at 1 Myr);
4862131 a new sculpted radial massif; 168007 returns to the law's own forms; 3297085 (0.02 Myr) and 8791739 (7 Myr) a MUSH — a
blurred plateau with fine noise, weaker than today's valleys: the placement AVERAGES four windows' forms at every point, which
flattens each massif's slopes, and the joint law (n 2.2) barely cuts low slopes. The cure is step 3's (each point its dominant
massif).
- 2026-11-08 — B215 STEP 1's STEP RULE MEASURED (5121968, the law's 10 Myr): halving the transient's first step and its growth
(50 kyr / 0.25 → 25 kyr / 0.125) keeps the same massif (the great valley, the spurs); pointwise RMS 402 m (the valleys move),
the readings within B47's tolerance — mean 3 371 / 3 177 m (−5.8 %), over 35° 58.1 / 57.4 %, over 55° 7.1 / 6.0 %. The long
time (168007, 1 439 Myr) lands on A steady state, not today's: its drainage is the asset's (RMS 387 m from today's; relief RMS
617 / 466 m).
- 2026-11-08 — B215 STEP 3, MORE FORMS PER FAMILY. THE FAMILY: the six meshes' forms plus the eight Gaia mountain stamps
(`voxeldust-assets/nm/forms14`; the eight Gaia hills, with high edges, are a hill family, not used). REPETITION
(`surface_bench --repetition`, 1 252 353 mountain nodes): 6 forms — 16.7 % of mountain neighbour pairs share a form, a 12 × 12
node view (~100 km) holds at most 25.6 copies of one form on average (44 at most); 14 forms — 7.1 %, 13.8 (27); each copy turned
and mirrored. THE COMBINATION MEASURED (the pulse law, 3297085 / 8791739 / 5121968): the four square windows' weighted MEAN
blurs four massifs into a mush at young or slow stands; their HIGHEST ("dominant") shows the 8 km grid's squares and straight
creases (8791739, 5121968) and hard lobes (3297085) — refused (B58). BUILT (`asset_forms::TryForms::irregular`, the bench's
`--irregular`; the game's `VD_TRY_FORMS_IRREGULAR=1`): each mountain node's massif at a seeded offset within half a node, a
radius of 1–1.5 nodes, a round `cos²` window, the massifs over a point combined by their 4-norm; the start HOLDS EVERY NODE'S
MEAN (the change's node mean taken off, between the nodes by the rises' weights; the means 2 910 / 2 016 / 400 m against today's
2 893 / 1 998 / 285 m, the square mean's 3 371 / 2 244 / 558). THE PICTURES: no grid line anywhere; 5121968 a sculpted massif;
8791739 softer than today's ridges (over 55° 19.9 % against 8.8 %: fine steep facets); 3297085 (0.02 Myr) smooth blobs — the
meshes are 1 km squares, 100–250 m tall (the glb bounds), stretched to 16–24 km, so a fresh form's own features are 0.5–1 km
wide until the law's erosion carves them. The owner's look owed; one law and one placement for the bench and the game
(`vd_bins::asset_forms::at`, `draw`, `mountain_share`, `load_forms`).
- 2026-11-08 — B215 STEP 4, THE TRANSIENT'S SPEED (5121968, the pulse law, irregular massifs, 14 forms; 25 tiles on 14 cores).
MEASURED (temporary counters, removed): the transient's core-seconds — the start's placement 71, the drainage built every step
271, the implicit roots 488, over 990 steps (~40 a tile; tiles with old points run to 1.4 Gyr). CURED, the same law: (1) the
placement read ONCE a point, every node's mountain share read once per world (`asset_forms::shares`; the shard's `Ctx`) —
71 → 16; (2) Newton STARTS at the lesser of `x₀` and `L·(x₀/c)^(1/n)` (where the erosion term alone reaches `x₀`; still over
the root, so the fall from above holds; `solve::joint_root_from`, the macro solve's `joint_root` unchanged), the transient's
own tolerance a millimetre (`TRANSIENT_TOLERANCE_M`, under the tile's quarter metre); (3) THE TRANSIENT SETTLES BY THE FINE
ROUNDS' LAW (no held node's mean moves `SETTLE_M` = 5 m in a step; a point's own change never settles — the drainage keeps
capturing — so a quarter-metre point rule never fired) — 990 → 636 steps, roots 488 → 213, drainage 271 → 137 core-s. A tile
88 → 63 s against the steady solve's 36 s on the same contended cores (the transient's own cost halved); THE SAME GROUND
(RMS 0.4 m against before; every reading equal). MEASURED AND NOT TAKEN: the step growth 0.5 (388 steps; RMS 302 m, over 55°
+1.8 points, the valleys moved) and the drainage built every second step (−8 s a run). The bench's "128 m tiles in" time held
the pulse law's one-off setup (the 8 km land and belts, ~70 s): in the game it is once per world, or a per-node word at the
next world move.
- 2026-11-08 — B215 STEP 2's BUILD AND B217 (the owner: "We would deal with the solving performance later. Proceed with the
agreed order"). THE ADVANCE CALCULATION in the shard (`fine_source`: `ahead_begin` / `ahead_serve` / `ahead_finish`; the store's
`FineForm::Far`, family 17; `tile::water_range_cut`): every land and shallow 128 m tile (47 682 on the home planet; a node over
the sea or under it by less than 200 m), nearest the first view's tile first, served as idle work after the views and the far
lakes; a tile no view reads finer than level 2 keeps ONLY its far copies (levels 2–5) and its raws leave the store once their
nine tiles are done; a view reading a tile only at level 2+ is served from a stored far copy without a solve. MEASURED: the
"before" from 150 km at 75 s after login — 1 084 of 2 036 pieces on the 8 km rows (the far ring smooth past a line); the
advance's pace ~1 tile / 10 s while two far planets re-solved for the new build (a raw 45–160 s on the idle share) — the "after"
picture owed once the stand's region is done. FOUND: `fine::tile::tests::a_water_record_carries_its_planes_back_and_its_means_
count_the_water` fails at the last commit too (registered, D-TERRAIN-15).
- 2026-11-08 — B217 TEXTURES, STEP ONE: THE COVERAGE-KEPT HEIGHT BLEND (the surface design §6.3 item 4). The import tool's
`--height-cdf` pass (`vd_surface_import::height`) reads a built library's colour array back and adds each layer's heights'
distribution at every mip (65 even heights a mip) to its sidecar — `voxeldust-assets/built22` (built21's arrays hard-linked,
3.3 s); the client's header carries it (`detail::CDF_VEC4S`, 212 `vec4`s a layer); the shader maps each read height to its
QUANTILE (`height_quantile`, uniform over the layer at every mip) and `height_blend` chooses each pixel's class: the rock where its
own quantile passes `1 − rock` (the soil fills the rock's hollows), the snow over the cover where its quantile stands over the
cover's by the triangular threshold of its share — every class covering exactly its share (the mean the law colours', the far
view unchanged), soft over 0.06 of quantile, fading back to the shares as the textures fade. The bench's switch 131072 draws the
blend before it. PICTURES (built22, the window's path): 168007 at 2 m — before one smear of soil and rock, after grey rock slabs
breaking through the brown soil; at 120 m the rock-soil edges broken and rock flecks in the soil; 5121968 (dusk, snow in shadow)
barely changes. The frame's price owed a quiet machine (the advance and two far planets' solves held the cores: 50–135 ms).
- 2026-11-08 — B217 TEXTURES, STEP TWO: TWO KINDS A CLASS. Each texel's words carry each class's SECOND kind and the split
(`vd_client::substance::pack`'s fourth word, the fourth material array at binding 114); the shader sums the four texels around
a fragment by kind (`material_words`, `add_kind`, `top_two`) so a kind slides in across a texel's border; each kind at its own
law colour, the pair shifted so the class's mean is its law-colour mean (`kinds_blend`). MEASURED two ways at 168007 (2 m,
120 m; built22): (a) THE KIND BY THE TEXTURES' OWN HEIGHTS (their quantiles' difference) — the rock faces MOTTLED like camouflage
every few metres, the rock slabs at 2 m fewer and noisier: REFUSED (two rocks do not interleave metre by metre); (b) THE KIND IN
ZONES by the class's second-scale scan's quantile (25–90 m) — large zones of a lighter blocky rock and a darker one on the faces,
the 2 m slabs near step one's; the zones follow the scan's pattern, not the geology (the outcrop rule, C14: each bed by its
height, is the lawful road). (b) is the build's default; the owner's choice owed.
- 2026-11-08 — B218 (the owner on step two's pairs: "The one in the middle looks more believable"): the two kinds a class
CHOSEN BY THE TEXTURES' OWN HEIGHTS are the default (the zones behind the switch 262144); the light patches on the steep faces in
the zones' picture were the light rock kind, not snow (the snow share is `(1 − slope_rock)·word`, nought past 51°; a published
holding law, SnowSlide — Bernhardt & Schulz 2010, the hold falling as the slope's square — registered for the snow step). The GPU
pass times read nought on the headless path (no timestamps): the textures' price owed a quiet machine.
- 2026-11-08 — B217 TEXTURES, STEP THREE: MORE SCANS A KIND (the owner: "Proceed"). Twelve second CC0 scans (Poly Haven, MD5-
checked into `cc0/polyhaven/`, `SOURCES.json`): basalt `rock_08`, granite `rock_boulder_cracked`, sandstone
`worn_rock_natural_01`, limestone `rock_01`, the weathered face `dry_riverbed_rock`, the young soil `rocks_ground_05`, the soil
`dirt_floor`, the developed soil `brown_mud_03`, the weathered soil `red_laterite_soil_stones`, the gravel `rocks_ground_06`, the
alluvium `mud_cracked_dry_riverbed_002`, the sand `coast_sand_01` (moss, grass and leaves left for the vegetation; snow's other
scans trampled; salt still a stand-in); the manifest's 31 layers → `voxeldust-assets/built23`. A kind's second layer is its SECOND
SCAN (`ground_lattice::variant_layers`, the uniform's last field `variants`); the shader shows it in ZONES by its class's
second-scale quantile (`kind_read`: a half, soft over 0.06; one read outside the band; the self-shadow reads the scan shown).
  BUILT AND SHOWN: `built23` imported (31 layers of 4 096², 13 mips, 1.94 GB on disk against built22's 1.19; 40 min on one
  core, every mip's decoded mean checked; the heights' distributions added). PICTURES at 168007 (2 m, 120 m and a new 600 m eye,
  account 1051; today's default on built22 beside the second scans on built23): at 2 m a zone of a stony-sandy ground in the
  foreground and stones through the soil; at 120 m and 600 m the rock faces less uniform, the soils near today's. The owner's look
  owed; the price (two scans read only in the zones' bands) owed with the textures' frame reading on a quiet machine.
- 2026-11-08 — B220 (the owner: "Go"), STEP ONE, THE PLANTS' COVER (S7): the life form by BIOME1 and the treeline (each node's
seasons its row's mean plus its climate cell's anomaly, the climate record's version 10) and THE GREEN SHARE by Cai et al. 2025's
law (the water's limit and the light's by the P model; record version 11 adds each season's sunlight at the surface and each
cell's humidity, 0.53 MB). Home planet's land (the bench's `--cover-map`): broad-leaved forest 45.9 % (share 0.84), grass 29.4 %
(0.46), scrub 22.5 % (0.61), conifers 1.1 %, tundra 0.9 %, bare 0.2 %; the dry interiors pale, the coasts green. The desert world
(no sea) and the home moon (no air) carry no life by the interim gate. The plants drawn as cover kinds (seven CC0 scans, their
law colours from splib07a spectra; the library `built24`, 40 layers, imported in 19 min by the tool's new `--reuse`: the 31
unchanged layers taken byte for byte from `built23`). PICTURES (plants off beside on): at the walker's scrub stand (168007) the
soils between the outcrops turn to dry-grass ground at 2 m, 120 m and 600 m (olive-khaki steppe; the rock bands unchanged); the
conifer stand (4731088) and the grass stand (1272) are bare rock at their eyes (the plants capped by the soil-mantled share), the
broad-leaved stand (3297085) in night (the day ~72 h); from 150 km the change is 0.7 levels (scrub and dry grass fold close to
the soil's colour; a forest's far look is its canopy, the trees' step). FOUND AND CURED ON THE WAY: pieces built before the
climate record carried no plants (they now wait for it as the sea does, only while the head announces it — the first form
rebuilt every land piece endlessly under a head that announced none); the depth prepass's material words (B217's pairs).
FOUND, REGISTERED (D-TERRAIN-16): a record recomputed at boot never reaches clients until the next boot (the gateway and the
client take the re-armed head as a re-answer). `VD_PLANTS=0` is the pictures' control. ★ THE OWNER on the first pictures: "I
don't see the grass or any plants, or even the green textures patches" → "green soil where the grass would be" → "Find proper
texture": the living cover now draws ambientCG's GREEN photo scans (CC0 `Grass001`–`Grass004`, `Ground037`'s moss for the
conifers' floor) at the LIVING canopy's law colours (green leaf spectra from splib07a; the first colours were the dry and litter
spectra), the library `built25` (40 layers, the default). PICTURES: the walker's stand at 2 m shows green turf between the
outcrops, at 120 m green alpine meadows on the benches between the rock walls; at 600 m green-olive meadow between the rock
bands; from 150 km over the walker's coast 0.47 levels (the far colour the shares' mean, lawful; that coast's scrub and rock under a
low sun shows no green — a daylight far view over the broad-leaved belt owed). The owner's look owed.
- 2026-11-09 — B220 STEP TWO, THE WET GROUND (S5), BENCHED (D-TERRAIN-17; sources `docs/investigation/2026-11-09/
wetness_sources.md`): Manabe's bucket by season from the chain's own seasons (each season's rain and PET per climate cell), each
node's soil its capacity. THE RANK RULE (TOPMODEL's curve, the design's static rank) REFUTED: with no drainage law the walker's
semi-arid stand read its whole ground saturated through its monsoon. THE STEADY-STATE LAW (O'Loughlin 1986; Montgomery & Dietrich
1994: a 16 m cell saturated where its upslope recharge passes what its soil carries down, loam's conductivity a named Earth
calibration) draws hollows and valley heads wet, spurs dry: the walker's nodes 24–44 % in the wet season's peak, none in the dry
seasons. The moon and the desert world hold no water cycle. ★ B221 (the owner: "Go") BUILT: the climate record's version 12
(each season's shares of its cell's rain and PET, 0.52 MB); each node's recharge by season (`substance::WetClimate`); the client's
16 m index planes (`crate::wet`, a 1 km halo) and each texel's wet share against its nodes' blended threshold (no node edge, no cell
square); the MUD a cover kind (CC0 `brown_mud_03`, `mud_forest`, the soil wet through by Lagarde at loam's porosity); `built26`.
★ THE BEACH LINES (the owner, mid-build: "show me the grass / forests areas visuals, also the beach lines"; sources
`docs/investigation/2026-11-09/beach_sources.md`): the drawn sea's waves under the record's wind (Pierson & Moskowitz), the
breaker (Komar & Gaughan), the beach face by grain (Sunamura 1984), the runup (Stockdon 2006): a beach where the 16 m ground at the
water is no steeper than its face, the wet swash sand (CC0 `damp_beach_sand_02`, `damp_beach_sand`) to the season's runup and the
dry sand to the windiest season's; the grain the calibration sand everywhere (an interim); `built27`. The owner's look owed (D-TERRAIN-17).
- 2026-11-09 — THE OWNER'S PICTURES (grassland, broad-leaved forest, the beach lines; the wet seasons): MEASURED with a count of
each map's texels — the wet law works (in the wet season 10 % of the walker's rung-0 texels, mean share 0.73, to 97 % at rung 5;
58 % of the forest stand's, 0.88) but the pictures do not change (0.2–0.4 levels, the frame's noise): the mud takes only the
wet share of the soil the plants leave (their cover ~0.85) — how wet ground under plants looks is the owner's question. THE
BEACH BEGINS AT THE SEA (cured: it had read only height and slope, so every low flat inland was sand): a sea cell of the 16 m
water map within the beach's width (`Shore::width_m`, 17 m at the coast stand). Seen: the flat coast's waterline steps on the
16 m cells, a ground spike near the 40 m eye (and posts on far horizons), an orange rim at every waterline (the shoreface under
the water no sand). The grassland's hills repeat as like bumps to the horizon; the forest stand is a flat plain with no trees
(the assets' step). All in D-TERRAIN-17.
- 2026-11-09 — THE BEACH AT A WALKER'S EYE (the owner: "Let's do those couple of shots", "Go with both"): the sand reads as
sand at 2 m. CURED: the near-eye relief's base samples that met no ground were uploaded as the piece origin's radius (the
walls, the needles and the far horizon's posts); the relief's base now reads the sea floor under the water (no slivers at the
waterline); the beach's slope is the profile's from the sea (the green strip: 52 → 68 % of the reach's points sand); a texel's
beach share is of its ground over the water. Open: one orange relief quad near the eye; the sand's kinds by law (CC0 scans
found, the owner's picks owed). D-TERRAIN-17.
- 2026-11-09 — B220 STEP TWO CLOSED (the owner: "Commit and push. Agreed, proceed. Please find and download textures you
required"): committed `42c574d` and pushed (`origin/perf`); twelve CC0 scans downloaded and verified; the wet ground's mosses,
the sand by its source (basalt dark, limestone carbonate, a warm sea's all carbonate by Laugié's 18 °C), the shingle by the
gravel's faces, the wet rock by Lekner & Dorf, the banks' capillary band; `built28`. The home planet's coasts in the lit window
reach 16.6 °C at the warmest: no shell sand by law there. SEEN: the forest's wet season as bog moss, the basalt coast's dark
sand strip, the steep coast's rock to the sea, the new pale sand near the eye; the banks' band and the wet rock and shingle up
close not yet framed (the bench's waterline misses the drawn coast); relief quads on the grass (cause open). D-TERRAIN-17.
- 2026-11-09 — THE BOUGHT SCANS (B178 Q7; the owner's CGAxis plan, "You can download listed textures"): thirteen CGAxis
scans downloaded (12 credits), their maps in `voxeldust-assets/cgaxis/`; the owner chose the mix from a sheet of each kind's
scans normalised and lit (basalt, granite, sandstone, limestone and shale each one bought scan beside a CC0 one or two bought,
the dark sand bought, glacier ice textured for the first time) and the importer's HUE RULE (one contrast factor for the three
channels; the cut layers imported again); `built29`. D-TERRAIN-17.
- 2026-11-10 — THE SLAB AT A WALKER'S FEET CURED: the engine's contact shadows marched the depth across the whole texture
while the window draws at 0.67 of it; the vendored march reads inside the main pass's rectangle (`PATCH.md`). Not the relief,
not the ground (measured: one surface under the eye). D-TERRAIN-17.
- 2026-11-10 — B220 STEP THREE, THE ROCK BEDS BY HEIGHT (the owner: "Commit and proceed"), BENCHED AND BUILT BEHIND
`VD_ROCK_BEDS=0`, the owner's look owed (D-TERRAIN-18). BENCH (`surface_bench --bed-kinds`, `substance_bench beds` on three
bodies): each 16 m cell's rock as the bed at its height (the generator's beds, the rock the 16 m solve erodes it as) draws
contour bands; on the belt stand (4731088) today's granite everywhere becomes shale and granite bands ~220 m wide, 26 beds up
a 5 km side; the home planet's land crosses 42 beds of 138 m (45 % hard), the desert world's 56 of 122 m (its deep-sediment
floors in one bed: whole basins sandstone), the moon's 263 of 94 m (its lowest land UNDER the beds' datum, bed −4 — a
defect). The hard beds stand barely steeper than the soft in the shape (36.6° against 34.3° at 168007; 35.2° against 37.4°
at 1272). BUILT: the drawing reads each pixel's bed (its height over the datum from the eye's, exact on the CPU, plus its own
over the eye's) and its texel's two heaviest provinces in their split (no lattice line). PICTURES (2 m and 120 m, on and off,
six stands): the near rock changes kind and reads natural at 2 m; from 120 m the bed contacts are horizontal lines across
every hill, knife-sharp and high in contrast (pale limestone over dark shale at 1272) — a layer-cake look; one rock a bed
replaces B218's two-kind mottling (4862131 one smooth tan). Horizontal beds on the folded belt and the basement (83 % of the
land) are the generator's today, geologically a flat-lying stack's only.
- 2026-11-10 — RULING B222 (the owner: "Let's do the recalculation if needed when the proper laws will be done, ideally tested on
the bench with visuals, but make sure that we have enough disk space"): THE ROCK'S STRUCTURE BY LAW FIRST, benched with pictures,
the world moving only when the laws are done (with the queued generator items). Two read-only literature studies started:
`docs/investigation/2026-11-10/folded_belt_structure_sources.md` (the belts' folds, axes, thrusts, the internal zone) and
`cover_and_basement_sources.md` (the cover's base and the outcrop rule, the basement's look, the tilt by uplift, rifts, airless
bodies). THE DISK (MEASURED): 13 GB free of 460; the home planet's store 32 GiB (12.9 GB on 2026-10-14, 23.6 GB on 2026-11-07:
older fine versions' rows and the advance calculation's raws and far copies, 47 682 land and shallow tiles), the desert world's and
the third planet's 0.27 GB each, the worktree's build folder 27 GB (debug 9.5, release 15, bench copies 2.8), the scratch folders
3.9 GB. At a generator change every stored fine tile turns unread; `store_prune` after the new 8 km world lands copies only the
live rows (a small fresh file), the old file then the backup to remove — the room the move needs. The advance calculation's full
size on one world version UNMEASURED (to read at the move).
- 2026-11-10 (later) — B222's FIRST BENCH: THE COVER'S BASE THROUGH THE SOLVE, THE OUTCROP RULE AND THE FOLDS. The bench copy
(`crates/bins/src/solve_copy.rs`) carries each tracked inherited cover `C`'s base as a passive marker (moved by uplift, subsidence
and rebound, never by erosion; reset where the ground rose from under it — a new unconformity); `substance_bench cover-solve` /
`cover-map`, `surface_bench --bed-kinds --base=…` (each 16 m cell under the bilinear base the basement, granite or basalt by
province; over it the bed counted from the base, folded in belts by Biot's wavelength, the chevron lock at 60° and the axes along
the plate boundary). THE COPY HOLDS: the moon byte for byte; the home planet's rows, pyramid and coast mask byte for byte (3 600 s on
12 cores, 23 GB at its peak — two planet solves at once ran the Mac out of memory and both were reaped; one at a time), the copy
writing no lake ages (24 468 in the stored world; unread here). MEASURED (the nodes' mean heights): the home planet's basement bare
on 87.5 % of the land with no inherited cover, 64.8 % with 1 km (Earth's GLiM ~20 % crystalline, 64 % sediments: readings); the
moon 24.9 % (its cover the craters' ejecta, median ~1 km where it stands, as the megaregolith's ~2 km). THE STANDS: the belt
(4731088) 100 % granite at 0 m, 89.6 % at 1 km (the folds 3.9 km apart by the wedge's stress, 5.7 km by the Zagros 40 MPa, limbs
32–50°, only along the south-east ridges); the plain (168007) 100 % granite (~2.1 km of rock worn off, nothing laid back); the
raised deep sediment (1272) 100 % basement (uplift 8.3 km, the base 0.4–8 km over today's ground). THE CAUSE: the solve only takes
rock away — the accommodation laws are missing (the thermal sag, the margins' and rifts' subsidence, the foreland's flexure, the
sea-bound rock laid on the shelves; `cover_and_basement_sources.md` §2.7). Pictures and the owner's three questions on the private
page https://claude.ai/artifact/Ux2RZ9jp89RCdRhSMtEYXi (recommended: bench the four laws one at a time; the inherited cover decided
after them; the fold stress the Zagros's named measurement). The desert world solving; nothing in the game, nothing committed.
- 2026-11-10 (evening) — RULING B223 (the owner: "Proceed"): the four accommodation laws benched one at a time in the solve copy,
the thermal sag first; the inherited cover decided after them; the fold stress the Zagros's 40 MPa, named. LAW 1 WRITTEN (bench
only, `solve_copy::ACCOMMODATION_SAG`, `substance_bench cover-solve … sag`): McKenzie 1978's syn-rift and thermal sag, AIR-LOADED
(the solve's rebound loads the fill), at each plate's last raise (the reworking law's time; a plate never raised never stretched),
times the node's crust share; `β` a named scatter uniform on [1, 1.5] (Xie & Heller 2009, Allen & Armitage 2012) smooth at the
cratonic basins' 868 km (the zero-isopach areas' geometric mean); Angevine et al. 1990's `a` 125 km (scaled by the relief cap),
`α`, `T₁`, `κ` named. By the law a 35 km crust at β 1.25 sinks ~1.05 km, at 1.5 ~1.8 km. The control's land 22.15 % of the
globe. The home planet's sag solve queued behind the desert's (one at a time); the shelf law (law 4) researched beside, read-only.
- 2026-11-10 (evening) — B223's LAWS 2 AND 3 WRITTEN, LAW 4 RESEARCHED (bench only, switches `margin`, `foredeep`): law 2 the
rifted margin's post-rift cooling with `β = t_c/t(S)` read off the land's own thinned column (the syn-rift is the Airy height
already), `S·S_t(β)` where no boundary moves the ground; law 3 the belt's rise a load on its plate, the point-load deflection
`w = −P·α²/(2πD)·kei(r/α)` (Brotchie & Silvester 1969; `α` air-filled, the fill loads through the rebound) on the ground no
boundary moves, the belt keeping its own law's surface, the kernel to 12α (Kelvin's series tested: `kei(0) = −π/4`, the zero at
3.915, the volume the load's to 0.1 %). Each queued as its own home solve after law 1's. LAW 4's SOURCES
`docs/investigation/2026-11-10/shelf_deposit_sources.md` (a read-only agent): the sea floor's depth-dependent diffusion
(Kenyon & Turcotte 1985; Kaufman et al. 1991; the wave term by Friedrichs & Wright 2004), the share past the shelf an output
(readings: two thirds to 80 % over Myr, Carvajal et al. 2009); FOUND: the rebound sinks a marine deposit at 0.848 where Airy under
water gives 0.56–0.65, and the game has no sink for trench rock (the running sea would rise); eight questions for the owner
(the waves, `D_g`'s calibration — published values span ~34–10⁴ m²/yr —, the rebound under water, the deep sea's sink, the
lowstands, grain classes, compaction, SL6). The bench now prints the solve's whole rock to the sea.
- 2026-11-10 (evening) — THE DESERT WORLD'S COVER BENCH: solved alone in the copy, 8 822 s on 12 cores, 27.7 GB at its peak (more
than the home planet's 23), its ground the stored world's byte for byte before the lake record. No sea and no rivers: the solve
wears nothing, so its rock is exactly the inherited cover — base rock on 99.8 % of the ground at 0 m (the rest crater ejecta,
40 m – 1.7 km), none at 1 km. A dry body's rock is decided by `C_pre` alone until a wind law moves sand. `cover-map` now counts a
cover under one metre as bare (the rows hold whole metres; at 0 m the desert read 71.5 % by rounding): home 87.6 % / 64.9 %.
The page (version 1794337856-c44e) carries the desert map, the laws' progress and the shelf law's questions 4–7 for the owner.
- 2026-11-10 (night) — LAW 1 ALONE MEASURED (home planet, 3 287 s, 22.8 GB peak): THE SAG DROWNS THE CONTINENTS — land 22.15 →
11.73 % of the globe; 49.4 % of the globe sank (median 1 134 m, deepest 2 666 m: the freeboard-thickened crust deepens the
syn-rift term); what stays dry is the least-stretched ground, base rock bare 98.2 % at 0 m (control 87.6) and 74.6 % at 1 km
(64.9); re-basings 3.39 M → 0.29 M. The rock to the sea over the history 1.85 × 10⁸ km³ (414 m over today's ocean, no isostasy).
READ: the sag only makes cover together with law 4 (the sunken platforms are what the sea fills), and the freeboard law
(Wise 1974) balances the first land BEFORE the sag while Earth's freeboard is measured on cooled continents — asked as Q8
(recommended: the freeboard law balances the continents after their sag, benched with law 4). The bench's β noise (value noise)
draws blocky squares — a bench defect; gradient noise if the law is kept. Page version 1794341107-c83b.
- 2026-11-10 (night) — LAW 2 ALONE MEASURED (3 486 s, 22.8 GB peak): the margins sink in a band (15.7 % of the globe, median
243 m, deepest 607 m air-loaded) almost wholly UNDER TODAY'S SEA — the land's rock unchanged (86.6 % / 65.4 % bare, control 87.6 /
64.9), the land 22.15 → 23.61 % (the deeper margins hold more water, the sea falls). Law 2 is the shelves' room, working only with
law 4. The rock to the sea over the history 4.60 × 10⁸ km³ (1 196 m over today's ocean, no isostasy) — the size of Q7. Page
version 1794344584-5c3e. Law 3's solve running.
- 2026-11-10 (night) — LAW 3 ALONE MEASURED, FIRST RUN (3 493 s, 23.3 GB peak): the belts bend their plates (10.2 % of the globe
sank, deepest 2 826 m, the bulges and the faint second trough as `kei` predicts) but THE LAND'S ROCK IS UNCHANGED (88.2 % / 65.4 %
bare, land 22.56 %); 71 % of the sunk volume lies under today's sea. TWO CAUSES: (1) A BENCH DEFECT — the kernel crossed plate
edges, so an Andean belt bent the ocean plate beyond its trench; CURED in the copy: a load bends only the plate it stands on (the
kernel walked inside that plate, scaled so the plate takes the load's whole `ρc/ρm` volume — two at a straight edge, Turcotte &
Schubert §3.18's broken plate), re-solving. (2) THE FINDING FOR ALL THREE LAWS — `cover-map` now reads the land that sank over
100 m: still bare on 79.7 % (law 3), 72.8 % (law 2), 98.2 % (law 1). Sinking makes room but the solve's rivers only cut; they
lay rock only in closed hollows, so rock crosses a sinking plain to the sea. Earth's forelands and platforms fill by rivers
dropping the load they cannot carry (Davy & Lague 2009's erosion–deposition; its implicit O(N) form on the river tree, Yuan et
al. 2019 — written from the paper, FastScape GPL; Flemings & Jordan 1989; Paola et al. 1992; named from notes, not yet read at
first hand) — asked as Q9 (recommended: research beside law 4, bench the two together). Page version 1794348526-706e.
- 2026-11-10 (night) — Q9 RESEARCHED (read-only agent, `docs/investigation/2026-11-10/river_deposit_sources.md`; read at first
hand: Davy & Lague 2009, Yuan et al. 2019, Guerit et al. 2019, Hergarten 2020, Shobe et al. 2017): the law Davy & Lague's
erosion–deposition `D = V·Qs/Q` in Hergarten's rescaled form (eq. 34: a steadily uplifted range unchanged, the joint law's K_lp
keeps its meaning; rock laid only where the uplift is uneven), the deposit on each node's outflow folding into today's
`joint_root_from` with shifted inputs, Yuan's Gauss–Seidel coupling (n ≠ 1 one sentence, unproven); ONE named calibration V from
Guerit et al.'s 68 catchment–fan pairs (median ζ 17 yr/m, V ≈ 0.059 m/yr at n = 2; their Table DR2 needed to recompute at 2.2,
not found); price ~2–8 sweeps a pass; THE RISK convergence (B47's gate with twins from the first bench). The corrected law 3
(plate-bound, α 55.6 km at Te 37 km, kernel on the 32.8 km level) solving. Page version with Q9 filled.
- 2026-11-10/11 (night) — RULING B224 (the owner: "I agree with your recommendations, please proceed"): law 4 and the rivers'
deposit benched together; Q4 `D_g` ~10⁴ m²/yr marked second-hand; Q5 no waves first; Q6 the named sediment density 2 400 kg/m³
under water; Q7 the sea's rise measured; Q8 (a) the freeboard after the sag; Q9 (a). LAW 3 CORRECTED MEASURED (4 279 s, 24.0 GB
peak): the plates took the belts' load (7.30 × 10⁷ km³, `ρc/ρm` of it 6.19 × 10⁷), gains 0.97 / 1.00 / 1.13 at the 10th/50th/90th
(most reaches inside their plate); the open ground sank only 5.0 × 10⁶ km³ — 8 % of the bend, the rest under the belts, whose
own law sets their surface; the picture as the first run's (the sea bands are the plates' own ocean floor and drowned forelands);
land 22.65 %, bare 87.8 / 65.2 %, 81.6 % bare where today's land sank over 100 m. BUILT IN THE COPY (bench only):
`ACCOMMODATION_DEPOSIT` (8) — Davy & Lague in Hergarten's rescaled form on the sweep's own trees, Yuan's Gauss–Seidel per tree to
the integer fixed point (a two-state cycle read as settled and counted), the net rock handed to the game's own walk at each dry
chain's exit (the remainder carried), laid rock loading at 2 400/2 800 on land and (2 400 − 1 000)/2 800 in the lakes' fills;
`ACCOMMODATION_SHELF` (16, needs the deposit) — the mouths' book (the rock to the sea traced down the trees, the walk's rest past
full bodies spread in proportion, the traced share a reading) and law 4 as the implicit diffusion `∂z/∂t = ∇·(D∇z) + q/A`, once a
pass, on the coarse level resolving `√(D·Δt)` by eight blocks (32.8 km), only laid rock moving (the covered set by rounds), each
block's change laid lowest first on its 8 km sea nodes, the load at (2 400 − 1 030)/2 800. The game's solve: `BasinGroups`' fields
and `drain_to_saddles` made public (no behaviour change). The first wet-moon reading ran 44 min without settling (suspected integer
two-state cycles at the 64-iteration bound): cycles now detected; read again before any home solve.
- 2026-11-11 (night) — THE DEPOSIT MEASURED. The wet moon (the control test's water-bearing moon, bench only): its solve is
the climate's (~5 s a pass), the deposit's trees settle in 1.7–3.4 iterations (at most 9, none at the bound, two-state cycles
read as settled); the deposit lays almost nothing NET where the ground rises evenly (≈ 50 km³ against 10⁷ km³ cut) — the law's
own answer at `G = V/R ≈ 0.15`: the rivers deposit at ~15 % of their erosion rate, big rivers carry everything, rock stays only
where the ground sinks. FOUND AND CURED in the copy: a deposit under a sixteenth a sweep (~0.04 mm/yr, the size of slow
subsidence) was rounded away every sweep — each node now carries its fraction. THE HOME PLANET, DEPOSIT ALONE (5 935 s beside
the wet moon, 23.2 GB peak): 1.14 iterations a tree, 9 trees at the bound over the solve; the dry ground cut 5.93 × 10⁸ km³,
laid net 8.7 × 10⁵ km³; the rock to the sea 4.83 × 10⁸ km³; land 22.15 → 24.74 % of the globe; base rock bare 88.5 / 65.3 %
(unchanged). The deposit alone fills nothing: it works only where laws 1–3 sink the ground. The combined run (deposit, shelf,
margins, foredeep) solving.
- 2026-11-11 (morning) — THE SHELF ON THE WET MOON. First form: the covered set (the blocks holding laid rock, which alone
give) switched back and forth to its 64-round bound every pass, and the clamp made 5.2 × 10⁶ km³ of rock — the combined home run
on it was stopped. CURED: a block that gives more than it holds stays still for the pass (monotone switches), and a block left
under its basement borrows from the next pass's largest source. MEASURED after: 5.2 rounds a pass (23 at most, none unsettled),
the gradients 231 steps a round, all converged; handed 6.80 × 10⁶ km³, laid net 6.84 × 10⁶ (the carry closes it; 0.7 % borrowed);
the mouths' trace finds 100 % of the walk's rock; 30.6 % laid within 200 m of the sea's level. THE SEA'S RISE (Q7, measured):
the wet moon's 3 × 10⁶ km³ of water against 6.8 × 10⁶ km³ of rock reaching its seas — the sea rose 286 → 3 270 m and the land
fell to 1 007 nodes (12 175 with the deposit alone): with no sink for the sea floor's rock, the fill lifts the water over the
land. The candidate sink (Q7 (b), not yet researched): the ocean floor recycled at its plates' own turnover (`t_m`, the belts'
law), its laid rock with it. The combined home run solving.
- 2026-11-11 (morning) — THE FIRST FILL MEASURED (home planet; the deposit, the shelf, laws 2–3; 7 783 s, 24.2 GB peak): base
rock bare 87.6 → 50.6 % of the land at 0 m and 64.9 → 38.9 % at 1 km (Earth's ~20 % a reading); where today's land sank over
100 m (12.35 % of it) 37.5 % bare, the cover there 46 / 872 / 5 251 m at the 10th/50th/90th. The shelf: handed 5.43 × 10⁸ km³,
laid net 5.43 × 10⁸ (closed), 31.6 % within 200 m of the sea's level, 3.9 M node-passes of new land (deltas over the sea's
level); its covered set 27 rounds a pass (83 passes at the 64 bound; 2.4 × 10³ km³ borrowed and owed back), the gradients
converged. The deposit: 1.16 iterations a tree, 27 trees at the bound, laid net 2.3 × 10⁶ km³; the mouths' trace 77.3 %. THE
SEA ROSE 732 m over the history (Q7 measured): land 22.15 → 20.10 % of the globe, the long northern continent drowned into an
island chain, new coastal plains where the deltas filled the shelves. The rock to the sea 6.04 × 10⁸ km³. The cost: the
shelf's late passes ~20 s each, mostly on one core (130 min a solve against ~55). Asked as Q10 (recommended (a): research and
bench the sea floor's rock carried down at its plates' turnover; (b) accept; (c) the freeboard at the present). Page version
1794375771-44b7. Every law with the freeboard after the sag (Q8 a) solving.
- 2026-11-11 (morning) — EVERY LAW TOGETHER (sag with the freeboard after it, margins, foredeep, deposit, shelf; 7 969 s, 24.9 GB
peak): the land copy is the solve's land byte for byte (factor 1.3981); the freeboard balanced after the sag moved the factor
1.398 → 1.721 → 1.808 over its two rounds (unsettled, the fixed point near 1.85 — the next build iterates to a stop). LAND 26.39 %
of the globe (the continents no longer drown); the sag sinks 99.7 % of the land (median 1.69 km); base rock bare 52.8 % at 0 m,
44.6 % at 1 km (the fill without law 1: 50.6 / 38.9); the sea rose 2 862 → 3 644 m (782 m); the rock to the sea 7.85 × 10⁸ km³; the
shelf laid net 7.29 × 10⁸ km³ (closed), 34.8 % within 200 m of the sea's level, 19.9 rounds a pass (56 passes at the bound).
READ: the sag's deepest parts close into inland basins the rivers fill (Michigan/Paris/Williston-like); the platforms between stay
bare — Earth's were covered by its seas' high stands, a sea-level history the game has no law for. The β field now gradient
noise (no squares). Page version 1794383778-dbe5; Q10 (the sea floor's sink) owed the owner's word.
- 2026-11-11 (day) — RULING B225 (the owner: "Please commit all work. Please research the sea floor. … final renders … from
different height, all textures we currently support, clouds"): ONE LOCAL COMMIT `55a64bd` (B220 step 3, B222–B225), no push.
THE SEA FLOOR'S SINK RESEARCHED (`docs/investigation/2026-11-11/sea_floor_sink_sources.md`, read-only agent; Clift & Vannucchi
2004 and Peters & Husson 2017 read in full): Parsons' steady area–age state as a removal rate — the rock law 4 laid on oceanic
crust consumed with its floor, `s ← s·exp(−k·φ_oc·Δt)`, `k = 3/t_m` (the plates' turnover, the belts' law; home 225 Myr, the
residence 75 Myr; no new constant); Earth's checks (not fitted) the mean floor age 60 Myr against 64.2; the home planet's rise
predicted 9–13 m if the laid rock lies on oceanic crust — THE RISK the rock on drowned continental margins (Earth 42 %), which
the law keeps. WRITTEN in the copy (`ACCOMMODATION_SINK`, 64, needs the shelf; the end of the solve prints the stock on
oceanic and continental crust); the run waits for the renders (one big job at a time). THE RENDERS: the slot-8 cluster with
`render_poses.txt` (50 new eyes at 1, 10, 50, 300 km over the held stands and six orbit eyes), the window's path (the
reconstruction at 0.67, the one geometry pass, built29, the clouds on) and a new capture switch `VD_CAPTURE_CLEAN=1` (the dev
text and the ruler ball left out; off, the capture is the gates' byte for byte). The owner on the first: "Why it's all just a
solid Color?" — the far ground is each 8 km node's share-weighted law colours by design (the textures' mips end), and in
today's world one province's rock covers a plate (88 % bare basement: granite pink from orbit, the province's straight edge
seen); the geology patterns that vary it (the cover by the accommodation laws, the beds, the outcrop rule) are bench-only until
the world moves.
- 2026-11-11 (day) — B225's RENDERS DONE (37 shots, 24 on the page version 1794392105-300b, section "The game today, from orbit
to the ground"): orbit 6 000 km, 300/150/50/10/1 km, 600/300/120/60/30/2 m over the coast, grassland, forest, the wet walker's
stand and four mountain stands. SEEN: one colour a region from orbit to ~10 km (the far ground's node means; the province's
straight edge from orbit); the clouds read well from orbit to 10 km; from 1 km the relief carries the picture; near the ground
the textures show WITH DEFECTS — the grass–rock blotches (camouflage-like), the rock beds' dark stripes repeating identically on
steep walls (the wet stand), "forest" a flat olive floor (no trees yet). TWO DRAWING DEFECTS FOUND: horizontal bands where the eye
looks through the cloud layer's base (the wet stand at 600 m, the forest at 1 km); two mountain 2 m eyes under the drawn ground
(m1038 −0.85 m, m1042 −90 m and at night) — not shown. THE DISK: a cluster run takes ~11 GB of room while it runs (the open store
and swap; it returns at stop) — the captures stopped twice by the guard; room made: 26 old bench clients (2.7 GB) and the debug
build cache `target/debug` (9.5 GB, regenerable) removed; a watchdog (`disk_watch.sh`, scratch) brings the cluster down under
3 GB. The cluster down after the shots. The sink's home solve (every law + `sink`) solving.
- 2026-11-11 (day) — RULING B226 (the owner on the renders: "That's bad, we need to fix it … All rungs should show very
realistic and believable view — in reality nothing like this will ever happen. Rock horizontal contours are also not believable.
Please fix all defects you've found before we continue"). THE PLAN, each judged by renders at the same stands and heights
before and after: (5) THE CLOUD LAYER'S BANDS — a drawing defect, the cause read first (a read-only agent); (6) THE CAPTURE'S
EYES ON THE DRAWN GROUND — DONE in the tooling (`fix_poses.py`, scratch: each eye moved along its radial by the client's own
`altitude_m`; five moved, m1042 by +91.6 m) for the after renders; (3) THE GRASS–ROCK SPLIT BY THE SOIL'S LAW — the cause read:
the 8 km node's bare-rock share is spread evenly over the node and split by the textures' heights, so rock lands at random
spots; the cure the steady-state soil depth on hillslopes (Heimsath et al. 1997) at the fine level on both hosts, rock where the
soil is nought, the textures only breaking the boundary (a design study, read-only agent); (4) THE FOREST FROM ABOVE — the
canopy's measured colour where the cover is forest (same study); (2) THE BEDS — no beds on unlayered basement, the beds tilted
and folded by the structure laws (B222), their thicknesses not uniform; (1) THE FAR VIEW — the cover and basement by the
accommodation laws (the outcrop rule; boundaries follow each place's history, not the plates' straight bisectors) and the 128 m
fields read at the far rungs. (1) and (2) move the world (a generator change with the bench's laws, the sink's result first) and
need an SL6 word on the cover's base reaching the client.
- 2026-11-11 (day) — RULING B227 (one view at every rung, only coarser; real textures where they belong, by law; no mimicry;
Oregon's soil constants). THE CLOUDS' TWO "BANDS" READ (read-only study): the forest's horizon strip IS the clouds — the shell's
bottom under the sea at some texel (`floor_range`'s lowest base), `ray_near_far` (`clouds_march.wesl`) ending a ground-stopped
ray at the deeper sphere's crossing it never meets (−1: the whole ray dropped) — CURED (the ray ends at the ground's own crossing
when the shell's bottom is under it; built, not yet seen); the condensation level's own bound (no base under its ground) waits for
each parcel's ground. The wet stand's bands are THE ROCK BEDS BY HEIGHT (`bed_slot`, `ladder_fade.wesl:577-590`: one of the
province's four rocks a 138 m bed, the far rock at the bed's law colour at full share) — B226 (2), not the clouds.
THE BUILD ORDER (B226/B227): (A) THE GROUND'S SPLIT BY THE SOIL LAW (`docs/investigation/2026-11-11/ground_split_design.md` §3):
`soil_plane` in the generator on both hosts (Heimsath's production against Roering's nonlinear creep divergence from each 16 m
cell's slope and curvatures, Oregon's P₀ 268 m/Myr, h₀ 0.37 m, κ 0.003 m²/yr, S_c 1.25, ρr/ρs 2), the client's plane per held
16 m tile, the rock share at the reference pixel in two new detail arrays, the shader's split by it with the textures only in a
band one cell wide; THE SEAMLESS RULE (B227): the 128 m level decides each cell's amount (its law and the transfer measured from
the game's own 16 m fold) and the 16 m level only places it inside each 128 m cell (its mean kept), so every coarser rung is the
fold of the finer; (A') THE COVER'S KINDS BY LAW AT THE FINE LEVEL (the forest floor's litter, moss, soil, grass, the meadow's
flowers placed by the cell's wetness, soil depth and light, each with its real texture; no canopy); (B) THE BEDS by the
structure laws (none on basement, tilted, folded, thicknesses by law) and (C) THE FAR VIEW's geology (the cover and basement)
with THE WORLD MOVE after the sink's result and an SL6 word on the cover's base; (D) renders at the same stands before and after.
- 2026-11-11 (afternoon) — THE SINK MEASURED (every law + `sink`; 7 863 s, 25.0 GB peak): the sea 2 862 → 2 971 m (+109 m, against
+782 m without); to the mantle 9.55 × 10⁸ km³; the laid rock standing at the end 0.84 × 10⁸ km³ on oceanic crust and 2.18 × 10⁸ on
continental (the drowned margins, which the law keeps: the remaining rise); the rock to the sea 1.33 × 10⁹ km³; LAND 33.22 %;
base rock bare (no layered cover) 69.2 % at 0 m, 62.4 % at 1 km — the sea no longer drowns the low land, which keeps wearing; the
platforms' cover on Earth came from the seas' high stands (a sea level that changes over the ages: no law in the game,
registered for research). THE SOIL LAW BUILT (`crates/terrain/src/soil.rs`, 9 tests by name; `soil_bench` on the stored ground):
16 m bare 13–32 % at the eight stands in a pattern that follows the land, half of it the carved channels' banks; the 128 m law
alone ~0 %; the closure 15 % of the variance — RULING B228 (the channels the river's ground; re-measure; then the 128 m decides).
Page: the sink's section.
- 2026-11-11 (afternoon) — B228 MEASURED: THE COARSE LEVEL CANNOT DECIDE. The river's ground by its own laws (`soil::river_share`:
the cell's wet share as the river's width over the cell — Leopold & Maddock through the carve — widened to the meander belt, 2.7
widths, Leopold & Wolman 1960) is only 0.5–1.0 % of the land (the median mark a 6 cm rill): the "banks" were the hillslope's
gully walls, rock by the law. Hillslope bare 11.0–17.2 % at seven stands, 27.5 % at 3297085. The closure from 13 of the 128 m
level's own fields: each alone R² ≤ 0.06; the best product (5×5 relief × −∇²z) 0.121 in sample, 0.097 leaving a stand out; a
far pixel's colour error by 8 km node: median 1.16, 90th 3.33, worst 10.96 display levels (57 % of nodes past one). FOUND: THE
16 m ROCK SHARE JUMPS 0.08–0.27 FROM NODE TO NODE WITH STRAIGHT EDGES AT TILE BORDERS (168008 at 21.7 % against 13.7–17.8 %) —
a seam inside the 16 m ground (W16/B81), unseen by any 128 m field; its cause being read before the closure is measured again.
`soil.rs` (`river_share`, `Ground`, `ground_plane`, `tile_ground`), `FineBook::wet0`; 13 tests by name pass.
- 2026-11-11 (afternoon) — B229's TWO CAUSES READ. (1) THE PROVINCE SEAM: `fine/l2.rs` `solve_l2_beds` (~325-337) gives each 16 m
point its own 8 km node's province (and `l1.rs` ~805-813 at 128 m, erodibility), so the erodibility, the beds' hold and the
family's envelope step on the node's straight edge — in the heights (168007|168008 past S_c 6.6–7.2 → 17.8–18.8 %; both
neighbours' solves show the step: the input, not the stitch). The node offsets are ~12 % of the closure's unexplained variance;
removed, 47 % of nodes stay past one level. (2) THE NON-CONVERGENCE (`fine_converge` bench, switches `SteadyBench` in
`refine.rs` `steady`, bench only): a LIMIT CYCLE where a softer bed lies over a harder (each point's bed read at its own last
height: no fixed point; 480–2 570 points change bed a pass, moves anti-correlated) since B202/B206, and a SLOW DRIFT of B97's own
form (92 % of points at tan 35°, the half step relaxing long threshold chains; B97's form settles at 96–286 passes at 168007 and
not by 180 at 5121968); `STEADY_BOUND` = `l1::FINE_ROUND_BOUND` = 180. THE CONTACT RULE (each point's bed read at the height its
own form gives it, walking up from its receiver's bed; a point whose bed's form falls under the bed's base stands at the contact)
ends the cycle; with a full step where the receiver held, 211–793 passes, 53–144 s a tile (today 36–51 s at the bound) — but
SETTLED NEIGHBOURS AGREE LESS where they overlap (15.3 → 19.5 m RMS at 168007): each tile's steady state is its own drainage,
picked by its rim; a domain cure owed. THE WORLD MOVE DESIGN (`docs/investigation/2026-11-11/world_move_outcrop_design.md`): the
bench's laws into `terrain::accommodation` (generator 30); the cover marker as a STRATIGRAPHIC COLUMN per node (packages: top,
age, setting, sand share, fold bit); THE CLIENT CANNOT DERIVE IT — an SL6 ask, a structure record in `ArtifactTile` (ARTIFACT 11),
~19–90 MB coded for the home planet (S0 measures it); `rock_at(dir, h)` one function both hosts (contacts by the rows' Catmull–Rom
kernel, folds by Biot's wavelength on the Zagros' 40 MPa, beds by Poisson/lognormal thickness laws); the fine solves and the
drawing read it (`bed_slot`/`BedTable` retire); ~6–9 weeks in slices S0–S6, each ending in renders; nine questions.
THE GROUND KINDS STUDY (`ground_kinds_by_law.md`) → RULING B230.
- 2026-11-11 (afternoon) — RULINGS B231 (the contact rule; the 16 m borders' cure designed first) and B232 (the world move's nine
questions; the litter its own kind with a measured colour; the third litter scan imported). THE CC0 LITTER SCANS DOWNLOADED
(Poly Haven `forest_leaves_03`, `leaves_forest_ground`, `dry_decay_leaves`, 4K, MD5-checked into `cc0/SOURCES.json`; the needle
litter `forrest_ground_03`, `forrest_sand_01` already held; Ground037 a mossy woodland floor, dropped from the conifers); the
draft manifest for built30 in scratch (`built30_manifest_DRAFT_living_leaf_colours.json`), not yet imported (the litter's own
colour first). THE WORK LIST NOW (B226–B232), each ending in renders: (1) S0 of the world move (bench: the stratigraphic column
in the solve copy, its measured size, the derived strike's error) with carbonate production researched beside; (2) the 16 m
border cure's design (agent) and the contact rule built; (3) the litter's law colour and kinds, built30 imported; (4) the flowers'
law researched (agent); (5) the soil field's client carriage and the shader's split (the far rungs after the closure measured
again, B229); (6) the litter's mass-balance law benched; (7) the world move S1–S6 (generator 30, the gate before it); (8) the
"after" renders at the same stands (the clouds' strip fix seen).
- 2026-11-11 (evening) — RULINGS B233 (no seams, no straight lines between kinds, at every rung — binding on every change) and
B234 (flowers out until a law; the bloom season mapped; a first-hand reading). THE LITTER'S LAW COLOURS MEASURED (§7 of
`docs/investigation/2026-11-03/ground_law_colours.md`; splib07a holds no litter, ECOSTRESS 1.0 does): broad-leaf litter
[0.291, 0.211, 0.124] (Misc Leaf Litter LL-1-87y, LL-2-89z; Quercus litter VH318–320), needle litter [0.225, 0.136, 0.076]
MARKED (dry needles of four conifers, not confirmed as floor litter); two kinds added (`GroundKind::LitterBroadleaf`,
`LitterNeedle`, ids 30–31, `ground_lattice.rs` EXTRA_WORDS; the node law gives them nought until the litter law); four targeted
tests pass. ORDER: built30 = built29 + the five litter layers (58); the grass and mossy stand-ins leave the forest floors IN THE
SAME CHANGE as the litter law (else 46 % of the home planet's land would draw flat), so no floor is ever untextured.
- 2026-11-11 (evening) — B235's FACTORY MAP (`crates/bins/examples/carbonate_factory_map.rs`, the stored climate on a
copy-on-write clone, 16 s): THE HOME PLANET IS A COOL-WATER CARBONATE WORLD — the reef window (yearly minimum SST ≥ 18 °C) covers
0.00 % of the sea (its warmest winter 16.6 °C, median 9.3); cool-water 98.9 % of the sea; the reef bench not due here; the
cool-water law waits for law 4's waves. TWO B233 DEFECTS FOUND: (1) THE SEASONS' ISOTHERMS STEP ON THE 2° CLIMATE GRID (vertical
runs to ~9°; the annual mean draws smooth isotherms, the 16-season anomaly the staircase) — suspected: the climate record stores
each season in whole kelvin while the home planet varies ~6 K pole to pole (confirm by one unrounded climate run when no planet
solve runs); the plants' seasonal cover reads the same anomaly, so the ground's seasons may step too; (2) THE STORED GROUND'S
STRAIGHT COASTS — the plates' straight boundaries (each plate a cell with great-circle edges, the margins blended across the
bisector, `land.rs`) draw long straight coastlines, seen from orbit; a law for the boundaries' shape researched (B236).
- 2026-11-11 (evening) — B236's STUDIES IN (`docs/investigation/2026-11-11/`): THE STORM WAVES (`storm_waves_sources.md`) → B237;
THE PLATES' BOUNDARIES (`plate_boundary_shape_sources.md`) → B238; MOSS AND LICHEN (`moss_lichen_sources.md`): no closed share law
on held fields (LiBry a process model with a 2 000-year spin-up), but a TIER 1 feather moss under conifers buildable from
published parts (Jean et al. 2019: moss 94 % under spruce, 12.5 % under birch where broad-leaf litter covers 95.5 %; the moss fills
what the litter leaves where the floor's light passes its compensation over the snow-free season); Tier 2 (lichens, the tundra's
split) needs a wet-day law; the moss/lichen/tundra scans on the buy list (CGAxis 6109 = the shale scan 6108 with lichen);
THE BASEMENT (`basement_variety_sources.md`): the metamorphic grade by a point's FORMER DEPTH `B − h` (S0's column base rides every
uplift: no new data) with a named geotherm; history before the first land unrecoverable (a named Earth reading + seeded scatter);
arc batholiths 153–306 km from the trench (one bit a belt node); greenstones need the raise age at the client; gneiss/schist/
amphibolite colours owed (ECOSTRESS refused downloads, 403), their scans on the buy list; foliation must turn with the strike
(a shader trial first); THE SEA LEVEL OVER THE AGES (`sea_level_history_sources.md`): on a static map the ridges' volume is a
constant the freeboard absorbs; no published law gives the supercontinent cycle from a body's facts (only Earth's named history,
Haq's curve refused — its amplitudes 2–2.5× too high by backstripping); GLACIO-EUSTASY lawful (the solve's ice kept in the sea: −5 to
−11 m today); NEW: THE CONTINENTS' AREA TERMS one-sided — the belts take in crust without shrinking a plate (≈ −140 to −190 m) and
the sag/margins stretch crust by β without widening it (≈ +0.5–0.6 km, ESTIMATE) — law 1's β over whole continents; R1 print the
land's and the bare platforms' height over the running sea per pass on S0's run (no extra solve). THE LITTER IMPORT stopped at
layer 18/58 (the disk heading under 6 GB: the importer holds built29 and the new layers in memory, swap on the same disk); rerun
after the home solve (≈ 8 GB RAM, 4 GB disk, ~1 h 45 min); the layer comparison tool built (scratch `layer_cmp`).
- 2026-11-11 (night) — RULING B239. THE WIND RESEARCH RESUMED (`docs/investigation/2026-11-11/wind_research_resumed.md`): THE WIND
LAW IS RIGHT, THE CELL FEEDING IT IS WRONG — given ExoPlaSim's own cell mass flux the chain's law gives its sea wind (5.70 against
5.68 m/s); the defect is the cell's mass flux `ψ = w·F/g_ms`, 15–35× too weak at the home planet's solstices (F ≤ 2 PW against
7.8–8.6; g_ms 20–30 against 13–16 kJ/kg; Siler's Gaussian share w 0.4 against ~0.9 — Earth fits that break at 55° tilt); "calm by
law" (B148) never read the wind; ExoPlaSim's 6.0 m/s is at ~140 m (≈ 5.0 at 10 m): the gap ~2.2×; seventeen attempts tabled; the
October readings (the replica, ExoPlaSim's run, NCEP/GPCP) no longer on this machine (rebuilt before judging). NEXT W-A (one-layer,
no world change): the eddies' transport by Lapeyre & Held (one named calibration), the cells taking the rest `w = 1 − F_e/F`
(Siler's Gaussian retires), the storm belts by the eddies' own transport; W-B (the magnitude, the two-layer winds inside the
step) only after a performance bound; six owner questions. → RULING B240 (W-A accepted).
- 2026-11-11 (night) — B240's W-A BENCHED, IT FAILS ITS GATE (bench only; the game's climate byte-identical — `climate-digest` on
`home29.art`: record `4e27d0c5aca7e00f`, season rows `a696ea11de92934e`, before and after). THE READINGS REBUILT outside the repo
(`~/voxeldust_earth/climate/`, the bench's default `VD_EARTH_DIR`, its README; scripts in `~/voxeldust_earth/scripts/`): ETOPO 2022 60″ → `earth_z.bin` (ocean 70.65 %), GPCP v2.3 and NCEP R1's 10 m LTM (sea median
4.06 m/s, the record's 4.1); ExoPlaSim NOT re-run (`~/voxeldust_earth/exoplasim/` gone, no gfortran/MPI here; its recorded readings
used, 140 m → 10 m by the neutral log law ×0.83). BUILT behind `VD_BENCH_EDDY_LAW=1|share|belts` (`seasons::wind::eddy_rows`,
`StepFields::{eddy_law, eddy_belts}`): Lapeyre & Held 2003 eq. 15 on Stone's ξ, `w = max(0, 1 − D_e/D)`, the belts by `|F_e|`;
`C` 0.448 on Earth's 45° (the 30° edge cannot fix it: subcritical there). MEASURED (sea, year median / 10–20° halves summer:winter
in the two solstice seasons): home today 2.3 (2.6:3.0, 2.0:1.2), W-A 3.5 (4.6:3.4, 3.1:2.9 — BACKWARDS both), ψ 0.45–0.58 × 10¹¹
against ExoPlaSim 3.7–6.0, a 448 m/s south-pole row (β⁻² as β → 0); Earth today 4.1 (5.6:3.8, 4.4:4.2 — backwards; NCEP 4.5:6.6,
5.4:7.0), W-A 10.9 (6.9:8.0, 6.3:8.0 — right sign), trades −11.8 at 29° (NCEP −4.9 at 17°), westerlies 42 at 63° (NCEP 7.0 at
53° S); aquaplanet today 4.3, W-A 11.7; the share alone: Earth 7.9, home 3.6. THE CAUSE: the chain's middle latitudes sit at
Stone's ξ ≈ 1 (the eddies' critical state, Schneider & Walker 2006), where a diffusivity thresholded on ξ is zero equatorward and
β⁻²-huge poleward — the direct cells run at full share to ~45°, straight zonal calm lines where `D_e = D` (B233 fails). Maps
`~/Downloads/voxeldust_wind_wa_2026-11-11/`. NOT built into the game; the world move does not wait (B240).
THE QUEUE AFTER B226–B240 (each ending in renders; one planet solve at a time; no straight lines between kinds, B233):
RUNNING — S0 (the stratigraphic column in the solve copy, its measured size, the derived strike's error; + R1's sea readings);
the bloom-season maps and the flowers' first-hand reading. NEXT, NOT TOUCHING THE SOLVE COPY — the wind's W-A (bench in the
climate chain); the forest floor's laws on the bench (the litter by its mass balance + Tier 1 moss, maps per life form).
AFTER S0 (they edit the solve copy or need the machine) — the litter library built30 imported again (≈ 8 GB RAM, 4 GB disk);
law 4's storm-wave term (B237) on the bench; the glacio-eustasy (R2, one home solve); law 1's stretching without widening (R4);
the plates' boundaries G1–G4 (B238, `land_copy.rs`); the basement's grade by former depth (B239); the season staircase's cause
(one unrounded climate run); the soil field's client carriage and the shader's split; then the world move S1–S6 (the convergence
gate before it, B232 Q9), the basin decomposition for the 16 m borders on the per-point rock (B239), and the "after" renders.
- 2026-11-11 (night) — THE ROBUST FORM BENCHED (the owner: "Bench the robust form"), IT FAILS ITS GATE (bench only; the game's
climate byte-identical — `climate-digest` on `home29.art`: record `4e27d0c5aca7e00f`, season rows `a696ea11de92934e`). BUILT behind
`VD_BENCH_EDDY_LAW=robust|robust-share|robust-belts` (`seasons::wind::eddy_rows_robust`, `StepFields::eddy_robust`): Lapeyre &
Held 2003 eq. 11 `D_e = C·β^{-4/5}·ε^{3/5}` with `ε` the heat engine's work by Barry, Craig & Thuburn 2002 (Lapeyre & Held eqs.
18–19), read per latitude: `ε = F·(−∂T/∂y)/(T·2πa·cos φ·p_s/g)` — it closes on the chain's own `F`, `T`, `β`, no `ξ`; `C` 0.333
(`EDDY_ROBUST_CONSTANT`, W-A's Earth 45° rule; `D_e/D` 3.003 at 1). MEASURED (sea median; 10–20° halves summer:winter, S- and
N-summer): home 2.8 (3.2:3.1, 2.6:2.1) against ExoPlaSim ~5.0 (3.0–4.9 : 8.0–8.3); Earth 5.0 (6.6:2.8, 5.6:3.3) against NCEP 4.06
(4.5:6.6, 5.4:7.0); aquaplanet 3.6 (4.4:3.1) — BACKWARDS on all three; share only: Earth 7.1 (6.9:6.6, 5.9:7.0), home 3.0, the
aquaplanet RIGHT (6.5:7.2); home ψ 0.34–0.38 against 3.7–6.0 × 10¹¹; settle home 14 calls (fails ≤ 12; today 12), Earth 10; cost per call +0.5 %;
no pole runaway (W-A's 448 m/s gone), the share smooth, Earth's year map without a straight calm row. THE CAUSE: the belts spread by
the eddies' HEAT flux put westerly stress into the winter trades (Earth's winter 15°: ψ the stronger, the wind 2.8–3.3 against
6.6–7.0 with today's belts); share only, eq. 11's handover is too gentle (`D_e/D` 0.6–0.7 at 30–35°, 1 at ~47°); on home the
eddy share reaches neither the shape nor the size (`g_ms`, `F`). NEXT CANDIDATE: eq. 11's `D_e` kept, the belts by the eddies'
momentum flux convergence (Green, White, Stone & Yao; §4.1 item 3) gated on Earth's and the aquaplanet's halves; the Earth pair and
W-B for home. The study's §8; pictures `~/Downloads/voxeldust_wind_robust_2026-11-11/` (the gate, maps today/W-A/robust with
arrows, the zonal wind against NCEP, ψ at the solstices, the eddy share). NOT built into the game.
- 2026-11-12 — RULING B246: the owner judges only from final views (renders in the game's drawing); on the ecotone renders
"stripes not good. Top view has strait divisions between areas" → "Continue": the beds' stripes and the far view's straight
divisions cured first (B226 items 1–2), renders before/after. W-B step 1 NO-GO (design doc §11): W-B parked. S0 reported (the
column: 6.4 packages a node, 312 MB raw; cover hundreds of km thick at some nodes — cause open; setting switches on the lattice;
derived strike median 12.9°, p90 70.7°) — the world move waits for its faults.
- 2026-11-11 (night) — B245 RULED ("Step 1 now, all recs (Recommended)"): W-B's STEP 1, THE GO/NO-GO, on today's slow code (the
aquaplanet and Earth's charter; no home-planet solve while S0 runs); the design's seven recommendations accepted; bench only.
- 2026-11-11 (night) — B245's W-B STEP 1 RUN: NO-GO (bench only; the game's climate byte-identical — `climate-digest` on
`home29.art`: record `4e27d0c5aca7e00f`, season rows `a696ea11de92934e`; no speed work, the gate unchanged). BUILT: the in-step
fixed point on the 180 row winds (`seasons::balance::StepFixed`, `VD_BENCH_STEP_FIXED=anderson|picard`), its Jacobian and line
probes, `chain-cool earth`. MEASURED: (1) no step meets 0.01 m/s — Picard's largest row change 7–10 m/s and Anderson's 4–8 m/s
after 12 solves, Newton on the step's own Jacobian 8.9 → 2.9 m/s; the map deterministic and smooth (0.02 m/s off linear over a
0.7 m/s move), its spectral radius 0.85 → 1.42 → 1.55 → 3.17 over calls 2–5 (a complex pair), the step's fixed point ~7 m/s from
the last step's winds, the mode on the trades and the lower branch at ±5–15°; (2) the year never periodic at ≤ 3 solves and 4
years a call (aquaplanet 0.9–3.2 K, Earth 0.12–4.7 K; Earth's winds 13 → 30 m/s call to call, growing); (3) THE SETTLE GATE
FAILS (the slab's seasons 3.98 K apart on the aquaplanet, 7.62 K on Earth; neither start settled in 8 calls); the cost ~37 s a
year (×4.2 the parked year). THE MODE IS PHYSICAL: the evaporation–wind feedback of a purely baroclinic cell (Neelin, Held &
Cook 1987; Emanuel 1993); nature's damping is THE BAROTROPIC MODE coupled through the surface drag (Boos & Emanuel 2008, read at
source), which the one-mode surface wind does not hold — not built (a law change). A reading from the unsettled states: the
10–20° halves the right way round on both bodies (Earth 3.6 : 5.8 and 5.0 : 5.9 against NCEP 4.5 : 6.6 and 5.4 : 7.0). W-B STAYS
PARKED, today's chain stands. OWED the owner's word: Q1 the NO-GO, Q2 the two-mode surface wind registered as W-B's prerequisite
(not started), Q3 the gate's premise of one state (no change now). The design's §11; pictures
`~/Downloads/voxeldust_wind_wb_step1_2026-11-11/`.
- 2026-11-11 (night) — B244 RULED ("W-B speed design (Recommended)"): after B243's laws failed, W-B's PERFORMANCE DESIGN NOW,
documents only, no code (the two-layer climate with the winds inside its step; a call within 4× today's or W-B stays parked);
today's chain stands; the world move does not wait. The owner's page shows the four laws' pictures (`wb_*`).
- 2026-11-11 (night) — B243's TWO LAWS BENCHED ("Two more laws on bench"), NEITHER CLOSES ON THE ONE-LAYER CHAIN (bench only;
the game's climate byte-identical — `climate-digest` on `home29.art`: record `4e27d0c5aca7e00f`, season rows `a696ea11de92934e`).
(1) THE BELTS BY THE EDDIES' MOMENTUM-FLUX CONVERGENCE (`VD_BENCH_BELTS=momentum`, `seasons::wind::eddy_momentum_rows`; eq. 11's
`D_e` kept): the QG Taylor identity under Green 1970's closure, one `K` through the troposphere, `drag = K·β·H·(ξ − 1)` — westerly
only where Stone's `ξ` passes one; MEASURED the law's own torque over the cells' easterly torque: aquaplanet −0.99…−0.89, Earth
−1.13…+0.31, home −21…−2.3 (the chain subcritical equatorward of ~50°): with the torque return kept the aquaplanet loses every
westerly (polar band 0.04 m/s), Earth's northern summers blow up (median 18.9 m/s, 81.5 m/s, 30 calls unconverged), home
unchanged; the alternatives (the tropopause mixed: −K·β·H; Green's depth at Held 1978's Charney depth: nought) close no better —
STOP. (2a) THE QE UPPER BRANCH (ratio 1 for Siler's 1.06), read offline on today's rows: g_ms at Earth's equator 0.8–1.5 kJ/kg
(ψ ×14–27), on home ≤ 0 on 34 of 90 rows (|F| to 2 PW) — ψ undefined, STOP, not built. (2b) THE LOWER BRANCH AS DEEP AS THE
MIXED LAYER (`VD_BENCH_LOWER=mixed`, the row's condensation level): moves `v` only, never ψ — the winds within hundredths of
today's. NOT ADOPTED; nothing to combine. FINDING: the belts' shape and the cells' mass flux are both set by the VERTICAL
structure one layer does not hold — W-B (two layers, after its performance design) is the road; today's chain stands. The
study's §9; pictures `~/Downloads/voxeldust_wind_belts_2026-11-11/`.
- 2026-11-11 (night) — B244's W-B PERFORMANCE DESIGN WRITTEN (documents only; no code, no planet solve —
`docs/investigation/2026-11-11/wind_wb_performance_design.md`). MEASURED (the parked bench, `chain-cool aquaplanet` profiled by
`sample` on a relinked copy keeping its symbols): today's chain 35 s here (17 s quiet) — mountain rain 43 %, the air solve 24 %, Gill
16 % of the busy CPU; a parked two-layer YEAR ~8.8 s here (3.7–4.1 s quiet) — its critical path SERIAL (the air's three conjugate
gradients under the flat air, 133 iterations a step against 18: 40 % of the main thread; the water's sweeps 29 %; the sea layer per
cell 29 %, its condensation level by Lambert's W the largest CPU item), ~1.4 of 6 threads busy. THE HOUR WAS THE LOOP, NOT THE STEP:
calls to the 30 bound × years 6–400 (never periodic) × ~4 s; the one run with the loop cut (the winds held) settled in 5 calls.
RECOMMENDED: the row-level implicit coupling (the cells' law reads only zonal means — the wind ↔ evaporation ↔ heating loop solved
by Newton on the 90 rows against a zonal-mean model of the step, the 2-D step once or twice with a full-approximation correction)
behind a numerics speed set (the serial solvers parallel by rows with ordered sums, a zonal-mean coarse correction for the conjugate
gradient, the flat air's two solves, the condensation level warm-started, Anderson on the periodic year); ESTIMATE [A] the cold
aquaplanet chain 34–75 s against the ≤ 70 s bound, home 1.2–1.4× today's, the macro solve +~2 min. THE RISK: a physical
evaporation–wind mode (Neelin, Held & Cook 1987) — STEP 1 IS A GO/NO-GO on today's slow code (3 days: the in-step fixed point's
contraction, the year's periodicity, the settle gate); 8–9 days if GO. Seven owner questions. Chart
`~/Downloads/voxeldust_wind_wb_2026-11-11/where_the_time_goes.png`.
- 2026-11-11 (night) — B234 DONE (`crates/bins/examples/bloom_bench.rs`, the stored home planet on a clone, 12 min on 6 threads;
PNGs in scratch `bloom/`): GRASS 32.7 % of the land; GREEN BY SEASON (s0–s15) 98, 99, 98, 90, 53, 25, 13, 19, 38, 60, 34, 6, 3, 4,
5, 60 % — cold dormancy peaks at s6 (87 %), dry dormancy at s12 (96 %, a hot dry summer): the grass's green and dormant look by
season now has its law's numbers; the bloom window (Last & Roberts's 0 °C cohort, 85–1 900 degree-days) two bands (autumn after the
drought s15–s3, spring s7–s10), a reading only. THE FIRST-HAND READING (`meadow_flowers_sources.md` §8–§9): the forb share closes on
no held field (NutNet's 94 sites: unrelated to aridity, p 0.98; only nitrogen and grazing move it); the bloom closes only as a window;
the petal cover one measured reading (0.9–1.2 % of the ground by drone, Anderson 2024) — ~3 display levels at a far pixel: FLOWERS
A NEAR-VIEW ELEMENT, later as plant models (B234 stands). B233 CONFIRMED: counting the seasons from the coldest drew 2° rectangles —
THE CLIMATE RECORD HOLDS EACH SEASON'S AIR IN WHOLE KELVIN per cell (the season staircase's cause, B235's map); the start rule
counted from each dormancy's end draws none.
- 2026-11-11 (night) — THE FOREST FLOOR'S LAWS BUILT AND BENCHED (`crates/terrain/src/substance/floor.rs` under the fence;
`kept_types` exposes BIOME1's kept plant types — evergreen against summergreen; `floor_bench` on the stored home planet; 29 tests by
name; maps in scratch `floor/maps/`): the litter by Meentemeyer 1978 [S, read], the leaf turnover by LPJ-GUESS's parameter set [S,
a model's], the lignin by LIDET [M, owed], the moss's light compensation 14 µmol/m²/s (Kangas et al. 2014) [S]. AGAINST JEAN ET AL.
2019: spruce moss 100 % (94.3 %), birch broad litter 100 % (95.5 %); the planet's conifer floor all moss (the light never binds —
no needle litter shows anywhere), the broad-leaf floor 90.9 % litter, 5.6 % moss, 3.5 % soil; grass 43.9 % living, 56.1 % soil;
scrub all soil (its shrubs are assets); 10.5 % of the forest past Meentemeyer's AET range. B233 FINDINGS: the floor's own edges are
HARD STEPS WHERE THE BIOME1 CLASS CHANGES (litter 1 → 0 at the forest's edge, living cover 0.4 → 0 from grass to scrub), ragged along
the climate's contours but SPECKLED node to node in the mountains — the life form's classes must hand over smoothly by law (an
ecotone) before the drawing reads them; the straight lines in the maps are the terrain's own (the plates' great-circle boundaries,
B238).
- 2026-11-11 (night) — B241 RULED (the ecotones: the climate, BIOME1 and TREELIM at each 16 m cell's own height, each cell's soil
water from its own bucket at its soil depth, two edge widths benched side by side — the law's sharp edge against the years' spread;
`ecotone_sources.md`); it rides the Tier 1 moss bench after S0. B242 RULED (the wind: Lapeyre & Held's eq. 11 with the eddies'
energy production by law, the same gate on three bodies) — RUNNING on the climate bench beside S0 (no solve-copy edits; the game's
climate byte-identical; its result as §8 of `wind_research_resumed.md`).
- 2026-11-11 (night) — B241 BENCHED (the ecotones per 16 m cell; bench only, nothing drawn, the world unmoved; `crates/terrain/
src/substance/ecotone.rs` under the fence, 8 tests by name; `crates/bins/examples/ecotone_bench.rs`; `ecotone_sources.md` §9–§10;
pictures `~/Downloads/voxeldust_ecotones_2026-11-11/`). THE TWO SPREADS READ AT SOURCE: Conrad 1941 (`v_r = 3 600/(p̄ + 60) + 13`
%, a mean absolute deviation; the years' rain a lognormal matched to it, a stated choice) and Huybers & Curry 2006 (the years'
air from the size of the year's cycle; its printed `+2.05` read as `−2.05` by its own Fig. 1e, its units an inference [EST]) —
both close on held fields (the row's rain; the record's seasons). FOUND: on a body with air the rows' air is the seasons' chain's
(the record's datum air less Γ·z), not the study's old closed form (−2.1 K off at the median; the chain's law −0.3 K); the demand
carried to the cell's air by Priestley–Taylor's own share. TEN STANDS (the eight + the treeline node of most relief + the
flattest forest–grass node): the node's squares GONE; the land changing its form 16–73 %; the treeline's spread 100–450 m across,
50–285 m of height (Earth's order); B233 — the boundary on node edges near chance, BUT where the RAIN decides the edge traces the
8 km rain field's bilinear geometry (straight km runs, stand 5 121 968), and at stand 1 272 the 16 m tiles' own border shows
(B231's cure unbuilt); the soil's α draws a crest-by-crest grass/forest MOSAIC in dry-season forest (rock moisture and the roots'
reach not in the bucket — the owner's question); the FOLD: a 128 m evaluation misses the 16 m mean by 0.05–0.34 in the forest's
share (OPEN); (b) per cell ~1 000 evaluations (80–290 s a tile) — the CLIENT'S PATH, (b) tabulated per node over air × capacity,
0.2–0.6 s a node and 20–40 ms a tile, within 0.03 at the mean. PLANET-WIDE AT THE NODE (a one-in-101 sample; the full maps wait
for the macro solve): BIOME1's own α moves 24.3 % of the soil-mantled land's forms — BROADLEAF 34.1 → 11.9 %, grass and scrub
up — by α's definition, not the soil (a fixed 150 mm bucket moves 31.4 %: the bucket's α never passes `min(1, P/PET)`, and the
55° tilt parts the rain from the demand). The desert world's store holds no fine tiles. Recommended: (b)
through the per-node table; the owner's look, the root zone, the rain's geometry and the fold owed.
- 2026-11-12 (night) — B241's ECOTONES IN THE CLIENT'S DRAWING, A BENCH SWITCH (`crates/client/src/ecotone.rs`, hooks in
`substance.rs`/`chunks.rs`; `VD_BENCH_ECOTONE=sharp|spread|spread-today-alpha|node|soil`, `VD_BENCH_ECOTONE_FLOOR`,
`VD_BENCH_ECOTONE_SOIL`; off = today's bytes; client-only, nothing shipped; `ecotone_sources.md` §11; 38 renders in
`~/Downloads/voxeldust_ecotone_renders_2026-11-11/`). FOUND BY THE RENDERS: (1) the plants alone change 1.7 display levels —
the drawing's life forms are near one colour and forests have no floor kinds placed, so an ecotone cannot be judged in today's
drawing; (2) three of four mountain stands are whole rock by the NODE law, the plants capped at nought — the per-cell soil split
(B228) must be drawn before a treeline shows; with both bench switches the treeline hands over down the slope (believable), the
plain shows the crest-by-crest litter/grass weave (the owner's question), the central landmass turns tan from orbit (BIOME1's
α). DEFECTS: rings at the rung handovers and a straight edge where the fine tiles end (the soil switch's fold), camouflage
blotches where two kinds share a texel (B218's blend). The far fold: 16 m to ~28–55 km, 128 m to ~110 km, node-read beyond.
- 2026-11-12 — B246's STRIPES AND FAR DIVISIONS: THE CAUSES FOUND, BOTH CURED ON THE BENCH, judged by renders only
(`docs/investigation/2026-11-12/stripes_and_far_divisions.md`; renders `~/Downloads/voxeldust_stripes_far_2026-11-12/`).
CAUSES, each shown by a switch in the game's drawing: (S1) the colour bands are the drawn 138 m beds at fixed radii on every
province, the basement included (`bed_slot`; `VD_ROCK_BEDS=0` removes them, and the contour squiggles from orbit with them);
(S2) the ledges are in the GROUND — the 128 m and 16 m solves read each point's bed at its height (B202/B206/B211: on the
basement the erodibility jumps up to 4.5× bed to bed), so `VD_ROCK_BEDS=0` keeps them; (D2) from orbit the grey square with
straight edges is the client's ROW-TILE SQUARE: outside it the far texels hold no node and draw today's paint (`TODAY`), so the
plants, provinces and beds stop at its edge (its colour does not move with plants, beds or the structure switch, stays after
240 s, and moves with the eye); and inside it a far texel reads 4 of its ~3 800 nodes; (D3) the textured parallelograms are the
far pieces over solved 128 m tiles against those on the rows (8 410 finished + 4 309 far copies of 47 682 land tiles, 26.6 %);
(D4) the plates' great-circle province edges — the folded belt's straight band and the snowfields' edge beside it, visible once
D2 is cured. BUILT behind bench switches, off = today's bytes: THE STRUCTURE INTERIM (`VD_BENCH_STRUCTURE=1`; the shard's fine
solves and the drawing: a basement province one massive rock — the shield granite, the rift basalt — and a layered one eroding
as its stack's harmonic mean (B203's rule) with Chuckanut's interbedded envelope and no hard bed's hold; its tiles under salted
words; `Province::massive_rock`, `BedLaw::structure`; test `the_structure_interim_reads_no_bed_at_any_height`); THE FAR FOLD'S
PREVIEW (`crates/client/src/far_fold.rs`, `VD_BENCH_FAR_FOLD=<file>` made by `examples/far_fold.rs` in 7–9 s for the whole
planet, 32 B a cell, 23.7 MB for levels 2–9: every far texel the area mean of its nodes, a texel over unheld rows the finest
level — the far shares of B178 Q5 the shard is to ship; test `a_fold_cell_is_the_mean_of_its_land_nodes`); the diagnosis tool
`examples/far_divisions.rs`. SEEN: the drawing half removes the bands everywhere; the ground half (slot 9 on copy-on-write clones,
755 tiles, 26.8 s a tile on contended cores) removes the ledges — the treeline's slopes become one rock's long planar threshold
faces with their channels, the ground under the stand 117 m lower (at m1030 the snow-on-treads stripes go with the ledges, the
ground ~123 m higher); faint evenly spaced horizontal lines across those faces stay with the clouds off and do not follow the beds
(cause open: the rung handovers' rings or the rock envelope's twelve tangent lines — a second pose higher decides); the fold removes the square, the pink
blocks and today's paint from orbit, 1 000 and 300 km. OWED the owner's word: the stripes' cure in the game ((b) the drawing half
now recommended, (a) the ground on the look), the far shares' build (2–4 days, approved data), D4 with generator 30, D3 the
advance calculation's completion. The ecotone switches untouched and off.
- 2026-11-12 — B247 RULED on B246's renders: (1) the structure interim's DRAWING half becomes the game's default (no bed at a
fixed radius, the basement one rock; the fine solves untouched); (2) its GROUND half stays on the bench until same-pose renders and
the faint horizontal lines' cause; (3) THE FAR SHARES (B178 Q5) BUILT — the shard's pyramid on an existing bulk arm, the client's
far texels from it. D3 (advance calculation) and D4 (B238, generator 30) unchanged in their places.
- 2026-11-12 — B247 item 3: THE FAR SHARES BUILT on the game's path (`docs/investigation/2026-11-12/far_shares_build.md`; renders
`~/Downloads/voxeldust_far_shares_2026-11-12/`, `<stand>_<height>_before|after.png` and PAIR/CROP sheets). The generator's fold
(`vd_terrain::far_shares`: each node's ground by the node laws and the plants' cover — the very functions a client runs on the rows
it holds — summed as integers into levels of 4 × 4 nodes up to a face of one cell; 26 planes a cell: land, bare rock, the 12
non-rock kinds, the 7 life forms' plants, the 5 provinces' shares; coded by the tiles' Rice coder over the land cells alone,
`fine::coder::encode_masked`); the planet's shard folds it once per world version (1.98 s on its solve cores in the game, stored
under `far_shares_key` with an input word that samples the laws' own answers, read at every later boot; every body with an
artifact folds its own) and ships it as the coast stream's parts after the mask (2.17 MB coded, 19.2 MB raw, 67 parts; an
existing arm, no wire change; the player's disk cache keeps the mask, never the record); the client splits it off the mask and
draws every texel spanning 3+ nodes, or over rows it does not hold, as the area mean of the nodes under it (the level its span
reads, bilinear, across the cube's seams). `VD_FAR_SHARES=0` the "before"; the bench switch `VD_BENCH_FAR_FOLD` retired.
SEEN (same poses as B246, back to back): from the pinned orbit and turned 12° the row square and today's pink are gone — the plants,
soils and provinces run limb to limb, as the bench preview; at 1 000 km the straight pink edge is gone; at 300 km, m1030's 300 and
50 km and the treeline's 10 km NOTHING changed (12× difference maps black: every texel there reads its own held nodes). STILL
SHOWING: the plates' great-circle edges (D4: the belt's band, the straight coasts), the solved/unsolved 128 m pieces (D3), a soft
north–south colour edge through the east continent (in the node data, also in the bench preview; cause not traced). Frame at the
pinned orbit unpaced: bimodal with the machine's other work (28–39 ms or ~120 ms) in both variants, no difference attributable.
OWED: HR5 for the new code (no coverage run, B74); a dedicated arm or not (the owner's word); the late-head gap at a world
version's first boot (DEFERRED D-TERRAIN-19).
- 2026-11-12 (evening) — B247 ITEMS 1–2 (`docs/investigation/2026-11-12/stripes_and_far_divisions.md` §5; renders
`~/Downloads/voxeldust_ground_fix_2026-11-12/`). ITEM 1 BUILT, THE GAME'S DEFAULT: the drawing paints no bed at a fixed radius —
`vd_terrain::substance::bare_rock` (the node law both hosts read: a basement province its one massive rock, the shield granite and
the rift basalt; a layered province its stack's quarters), the client's `pack` never sets the bed word; the drawing's
`VD_BENCH_STRUCTURE` and `VD_ROCK_BEDS` retired, the bed table and the shaders' bed path dormant; the ground half's switch is
`VD_BENCH_STRUCTURE_GROUND`; tests by name `the_bare_rock_is_a_basements_one_rock_and_a_layered_provinces_stack`,
`the_drawing_paints_no_bed_at_a_fixed_radius`; no pin moves (the cell pass's veneer band still reads the beds — registered in
D-TERRAIN-18). ITEM 2: the ground half rendered at FIXED ABSOLUTE POSES against today's on seven stands, each frame shot at the same
offset after its cluster's boot (the universe tick starts at boot: the pairs' sun within 0.01°); under the eyes the ground moved
−117 m (treeline), +123 m (m1030), +223 m (m1032), +72 m (m1036). THE FAINT LINES' CAUSE: THE CAP-ROCK BENCH (`vd_recipe::terrace`),
which the column rule still draws over the fine ground (B202 ruled it retired; never built) — the lines lie on the bed contacts
(B246's "they do not follow the beds" was wrong), are absent from the stored 16 m tiles (`examples/face_lines.rs`), stay on the
ground 300 m higher (not rings), and go with `VD_BENCH_CAP_ROCK_OFF=1` (bench switch, client and shard). Its retirement MEASURED
(`examples/cap_rock_cost.rs`): 268 of 4 374 cell-table lines and 238 of 1 458 mesh rows move (rungs 0–4), the world identity
holds, no stored byte reads it; a `GENERATOR_VERSION` bump would make every store refuse (every realm solved again) — the owner's
word owed. THE LOOK, HONESTLY: the ground half is PLAINER than today at every mountain stand (long uniform threshold faces, combs
of gullies, no crags or rock bands); today's ground with item 1's drawing reads better — the ground half waits for the world
move's column. The bench's far planets re-run their first solves at every boot and cannot land on this 24 GB Mac (registered).
- 2026-11-12 (evening) — B248 RULED on B247's renders: today's ground stays (the ground half on the bench until the world move's
column); the cap-rock bench (the faint lines) retires with generator 30; the references re-frozen at the next picture gate; the
cell pass's veneer beds until the volume step. NEXT: S0's faults (the column's thickness, the package count, the setting switches
on the lattice) on the bench, then the world move's remaining laws.
- 2026-11-12 (night) — S0'S COLUMN FAULTS CURED ON THE BENCH (`docs/investigation/2026-11-12/s0_column_faults.md`; bench only,
the game's solve untouched; pictures `~/Downloads/voxeldust_s0_faults_2026-11-12/`, S0 over the cure). FAULT 1 (columns to
570 km) was two bookkeeping defects in the bench's law 4, no missing law: (a) law 4 kept its own ledger of the rock it laid,
never lowered by the rivers', talus' or peak law's cuts, so the sea floor's sink carried down rock no longer there and dug pits
past −32 km that the fills then filled — CURED, law 4 and the sink read the cover that stands (`Shelf::base`, the column's own
`B`); (b) law 4 had no bound at the sea's level — a stage-by-stage reading (`VD_BENCH_SPIKES=1`) showed it raising 5 600–13 300
sea nodes a pass by over a kilometre, a few by 360–665 km, which the peak law spread as one-node walls at the relief cap — CURED,
the sea's level bounds the sea floor's fill and what does not fit moves on to the nearest room ring by ring. After both: the
cover at most 9.8 km (99.9th percentile 5.8 km), no node over 10 km, no wall, the talus and peak law's lay 3 × 10⁵ km³ (S0
2.3 × 10⁸). FAULT 2 (6.4 packages a node) — a package is now a FORMATION, one depositional system's conformable succession
between unconformities, the setting carried as fields (sand share, evaporite share): 0.70 a node, max 22; 72 MB raw, 22–30 MB
coded, 8–9 KB a tile at the median — B232 Q1's SL6 ask holds. FAULT 3 (settings on the lattice) — its three causes cured (the
setting a class node by node, a package a pass, law 4's 32.8 km block steps): fields interpolated by the drawn kernel, the
formations' age model in the bench's outcrop rule, law 4 laying toward a smooth bilinear floor; hard contacts on a node line
16.8 → 11.1 % (chance 5.1 %); what still leans on the lattice is the node's own footprint and two systems switching halfway
between nodes (interfingering by units proposed, Q3). FAULT 5 (eight stands bare) LAWFUL: all eight are belt nodes worn down
1–9 km under zero inherited cover; S4 needs stands that hold cover (Q4). READINGS MOVED: S0's sea held (+102 m) only because its
sink dug phantom rock; with cure (a) alone +639 m; with both +75 m (law 4 raises no new land for the rivers to recycle; half the
rock reaches the sea); land 34.4 → 29.3 % of the globe; bare land 68 %; the highest land 4.5 km (S0's 8.8 km was the walls). The
dry moon: 0.74 formations a node, one ejecta blanket of ~1.2 km. NEW DEFECT: the bound fills platforms exactly to the sea (1.4 %
of the globe within a metre of it), where the drawn coast leans on the lattice — the graded front (law 4's own obstacle problem)
and the rivers' topset benched next. Five owner questions (formations, the SL6 size, interfingering, the render stands, law 4's
cure into S1). DEFERRED D-TERRAIN-20.
- 2026-11-13 — B249 RULED ("Accept all five"): the formations, the SL6 size, the interfingering (S2/S4), render stands with cover,
law 4's cures into S1 after the graded front. The solve copy's control test fails on the artifact digest at `78714e5` too (run
alone on the committed tree, 86 min: the climate part) — pre-existing, its cause owed. NEXT: the graded front on the bench, the
control's digest cause, the stands with cover.
- 2026-11-13 — B250 RULED: the graded front's topset refused (rock reaches the sea at mouths without the water to carry it: a
full closed body passes its rock over a saddle its evaporating water never crosses); NEXT on the bench, in order: a closed body's
rock goes only where its water goes → the graded front again → law 4 with the storm waves. The copy's control cured (the lakes'
record). The cover stands picked by rule (the rule the pin).
- 2026-11-13 — B250 item 1 BENCHED AND REFUSED (the keeping walk stacks closed bodies' rock into columns up to 1 507 km;
the mouths' loads stay over 10⁻² for 9–21 % of the rock) → B251 RULED: basin integration (a closed body full of rock to its
spill passes its water with its rock), benched in the copy (`ACCOMMODATION_BASIN_INTEGRATION`, 1024). THE COPY'S CONTROL TEST
PASSES by name (6 h 10 min, release). THE STORM WAVES (B250 item 3) ON THE HOME PLANET: the wave base 1 / 10 / 51 m (10th /
50th / 90th), seas to 6.2 m — lawful and shallow under the calm winds; they do NOT cure the platforms (within 10 m of the sea
3.63 → 4.90 % of the globe, within 1 m 1.37 → 1.52 %; the ring fill still moves 5.35 × 10⁸ km³ on), the drawn coast leans
less on the lattice (kernel lines 10.0 → 7.6 %, chance ~5 %). The first integration run was STOPPED at pass 183 (a defect in
the bench code: two full bodies passed water back and forth, and a sweep added on the last sweep's water); cured, run again.
The moon test `the_moons_artifact_as_a_source` CURED (its one-tile line stale since the reach's margin of 2026-10-18; the
rule as documented; the test pins the measured eight). Study: `docs/investigation/2026-11-13/graded_front.md` §8.3, §9.
- 2026-11-13 (evening) — B251 BENCHED: basin integration does NOT change the mouths' loads (29.5 against 28.4 % of the rock
over 10⁻² of rock to water; bin by bin within a few points) and grows the ground within a metre of the sea (1.37 → 2.54 % of
the globe; an upper bound — its water was overstated, nested rings counted twice, cured in the copy, not rerun). THEN THE
PREMISE OVERTURNED BY MEASUREMENT: the high loads sat at small coastal catchments (90–100 %, under ten nodes) whose booked
"erosion" was 10–75 mm/yr on gentle ground 50–300 m high — impossible; set against the water each SWEEP's river carried, no
rock reaches the sea over 10⁻³ (0.0 % over 10⁻², passes 176–202). "ROCK WITHOUT WATER AT THE MOUTHS" WAS THE BENCH'S OWN
MOUTHS' BOOK (a pass's rock over the pass's last discharge after the mouths moved; rock kept at mouths the coast left released
passes later), never the game's. The graded front's walls (B250's refusal) read the same book. CURED IN THE COPY (the book
holds each mouth's water beside its rock; a left mouth's rock moves down to the river's new mouth; the readings and the fans
read the booked water). THE GRADED FRONT RUNS AGAIN on the cured book (one home solve, B250 item 2); B250 item 1 and B251 stay
behind their switches, not recommended. Also: the high loads were steady over the solve, not a pulse at pass 176 (§6.2
corrected). Study: `docs/investigation/2026-11-13/graded_front.md` §0, §9.
- 2026-11-14 (morning) — RULING B252: THE PLAN STANDS (the graded front's verdict → law 4 with the storm waves → S1–S6 → the
world move and its window look → B215's order; no re-ordering proposed without a measured cause). The graded front on the cured
book at pass 330 of 414 (started 22:45; ~3 min a pass, the fans one river at a time): 0.0 % of the rock over 10⁻² of rock to
water at every pass from 176; the fans' median slopes 1.7–4 × 10⁻⁴, the steepest 4.6 × 10⁻² (pass 190); THE HIGHEST APEX
1.5–2.6 km OVER THE SEA every pass — read on the finished ground (a fan from a high coast's mouth node would lay a raised shelf
over the sea).
- 2026-11-14 (08:17) — THE FANS ON EVERY CORE (the owner: "Please use all cores for it"): the graded front's run spent its passes
in one thread (`sample`: `fan_fill`, the lattice's neighbours and chords — 9 of 10 cores idle, 8–9 min a pass by pass 333).
`solve_copy::lay_fans`: the fans in their order in batches of 16 a thread, each batch planned at once on the ground the earlier
batches left (`fan_plan`: the writes, and the nodes read — the fill at the search's highest apex, the monotone fill reading
nothing else, with their neighbours), laid in order, a plan whose read nodes an earlier fan of its batch changed planned again —
the one-thread loop's bytes (test `the_fans_on_every_core_lay_the_same_bytes`: one thread against four, overlapping fans, bit
for bit). home_front3 STOPPED at pass 333 (its log kept as `solve.reference.log`); home_front4 runs the same laws and core count,
its log checked line by line against the reference.
- 2026-11-14 (09:05) — home_front4 matched the reference byte for byte (passes 176–184, every line) but planned again 48–52 % of the
fans (batches of 16 a thread: 422 of 878 at pass 179) — about 1.8× in the fans, no gain over the stopped run. STOPPED; home_front5
runs with batches of TWO fans a thread (the conflicts only within a batch) and each node's neighbours read once for the run (the
lattice's neighbours were ~15 % of the sampled time); the same test, the same reference check.
- 2026-11-14 (10:11) — home_front5 (batches of two a thread) matched the reference to pass 205 (129 lines) and planned again ~10 %
of the fans, but a 30 s sample read ~1.1 cores of work: the re-planned fans are the big ones (half the work, on one thread) and
each batch waited for its slowest fan (~1.3 planners busy while the main thread waited). STOPPED; home_front6 runs THE PIPELINE
(`lay_fans`: the planners plan ahead in order on the ground as it stands — the ground in atomic cells, each plan noting how many
fans it saw laid — at most two a planner ahead; the main thread lays them in order, a plan stale where a fan laid after its
`seen` raised a node it read or a neighbour, `fan_stale`, planned again; no batch waits). Tests: the same bytes on 1 / 4 / 12
planners (25 runs), the staleness rule. NEXT (bench code): the big fans' own probes on every core (the bisection's next levels
evaluated at once), the same bytes.
- 2026-11-14 (10:14) — home_front7 replaces home_front6 two minutes in: a fan planned again is planned WIDE (`fan_plan` with
`FAN_PROBES` = 6 helper scratches: the doubling's next seven apexes and the bisection's next three levels — seven midpoints in heap
order, walked by their outcomes — probed at once; `fills_at`), the same midpoints and the same bytes (test
`a_wide_fan_plan_is_the_narrow_one` on one, two and six helpers; the pipeline's test 15 runs of 15).
- 2026-11-14 (11:15) — home_front7 matches the reference to pass 200 (104 lines); passes 190–200 took 11 min as in home_front5. A
30 s sample at pass ~201: the shelf's pass is ~98 % of the main thread — the fans ~60 % of it (a quarter of the main thread
waiting for the next fan's plan from a planner, a third laying and re-planning wide), the obstacle rounds' own one-thread code
(each round's adjacency and vectors over the 554 496 coarse blocks) ~26 %, the CG ~10 % (`par::per_range` spawning its threads at
every call, ~3.5 %); the planners waited at the window ~54 % of their time. At these passes the fans are no longer the whole cost;
the late passes (8–9 min a pass in the one-thread run at 330) decide. The run is left to finish; NEXT for the later runs: a big
fan on the critical path planned wide by its planner (one shared helper pool), the rounds' one-thread code.
- 2026-11-14 (12:21) — home_front7 matched the reference to pass 240 (its log kept as `solve.kept.log`) at ~2.2 min a pass and
growing: the parallel planners help only so far, the cost is the search itself (fifty whole fills a fan). THE FAN BY ITS FLOOD
(`fan_plan`): each node joins at its THRESHOLD (the least over paths from the mouth of the highest `max(z + S·d, sea + S·d)` along
it), taken in threshold order by a priority flood; between thresholds the fill is linear in the apex (solved exactly), at a
threshold it jumps by the joining nodes' depth (the apex the threshold, the nearest joining node the front) — one sweep a fan,
the same law. Test `the_flood_lays_what_the_halving_lays` (the old search kept as the tests' reference `fan_plan_by_bisection`):
the same rises node by node, rock and reach in 16 cases (rough ground half over the sea, a flat sea floor; 10⁶–3·10¹¹ m³; slopes
2·10⁻⁴–10⁻³), the apex within a millimetre. The halving's wide probes retired. home_front8 runs it; its log compared with the
reference (a rounding-level difference possible where the front's rest falls on a whole sixteenth).
- 2026-11-14 (13:20) — home_front8 (the flood) reproduced the reference BYTE FOR BYTE through pass 180 (≈ 5 000 real fans laid
identically); at pass 181 one node of 6 606 over 1 km differs (a front's rest at a sixteenth's edge), at 183–184 a few, and by
~pass 190 the per-pass readings decorrelate to the solve's own pass-to-pass noise (`s0f/front/drift.py`: the rock to the sea, held
blocks, fans, the highest apex and the spikes differ by a median 1–15 % a pass, as the reference's own neighbouring passes do) —
the chaos twins' behaviour B54/B56 measured; the run is judged by its end state against S0 cured, the waves and the integration.
Pace: passes 178–200 in 11 min (home_front7: 176–200 in 17 min).
- 2026-11-14 (14:15) — home_front8 at pass 251 (~1.4 min a pass, 225–250 in 34 min; home_front7 1.5 min at 200–225). A 45 s sample:
the fans still ~half of the main thread (a quarter waiting for the next fan's plan while the planners sit at the window, a quarter
re-planning), their cost now the chord from the mouth to each node (`chord_m`: two bends a chord); the rest the climate's calls,
the deposit's groups, the lakes. FOR THE NEXT RUNS (not this one: a restart costs more than it saves at pass 251): each node's
direction read once for the run (`MacroLattice::chord_between_directions`, new in `vd-terrain`, its test in
`chords_between_neighbours_are_about_a_node`; the fan's chords one square root each), the same bytes on 1 / 4 / 12 planners with
and without the table (`the_fans_on_every_core_lay_the_same_bytes`). Expected end of home_front8 this evening.
- 2026-11-14 (22:39) — home_front8 FINISHED (37 119 s; max RSS 17.6 GB, peak footprint 27.1 GB; digest
`[9a9eb743e85135d5, 7d923dd050d69a04]`). THE GRADED FRONT'S VERDICT (`docs/investigation/2026-11-13/graded_front.md` §10):
within 1 m of the sea 0.352 % of the globe (ring fill 1.371), within 10 m 2.866 (3.627), the coast on a kernel line 6.1 %
(10.0; chance ~5.1), coastal nodes over 1 km 0.213 % (0.570), land 30.5 % (29.3); new land where the ring fill holds the sea
2.0 % of the globe, median 16 m; the mouths' rock to water over 10⁻³ 0.1 %. The thickest cover (12.5 km, six polar basins) is
Airy's fill of a 6.3 km basin (~16 km), lawful. THE FAN'S DEFECT: a mouth over the sea flooded its whole body at one key and
laid nothing (the "apex 1.5–3 km over the sea" readings) — CURED IN THE COPY (the mouth the source, the flood from its ring;
test `a_fan_from_a_mouth_over_the_sea_lays_its_rock_in_front_of_it`; the four fan tests pass), not yet run on the planet.
- 2026-11-15 — THE GRADED FRONT'S RENDERS (the owner: "Make renders, I need visuals"): six stands by rule (`column_bench
delta-stands`: the largest new lowlands and ring-fill platforms in daylight), 3 km and 30 km eyes, three worlds (today's game,
the ring fill, the graded front) on a clone of slot 8 in slot 9, clouds off, every texture on — 36 shots on the owner's page
(version 1794728384-ce5e). SEEN: the ring fill's sea-level platforms, node-square lake chains and stepped colour edges gone
in the graded front; LOW LAND DRAWN AS DENSE SMALL HILLS IN ALL THREE WORLDS, today's game included (the fine levels hold the
joint law's erosion form about each node's mean and no aggrading law — likely cause, unmeasured; registered in D-TERRAIN-20);
very low new land (4 m) drawn as shallow water by the same relief; the line where the hills end in the bench worlds is the
bench's partial fine solve (B125). FOUND BESIDE: the render chain's "home ready" check read the star system's log (the
planet's shard is the one whose body started as `planet-37edd5324e685aed`) and waited out its 20 min each world — cured in
the scratch scripts. NEXT, renders only (B252's order unchanged): the owner's mountains as a player sees them today (six lit
mountain stands of B212, walker / 120 m / 2 km / 10 km eyes, clouds on, every default), then 200 m and walker views of the
graded front's stands in the three worlds; then law 4 with the storm waves and the graded front on the home planet.
- 2026-11-15 (09:40) — THE MOUNTAINS AS A PLAYER SEES THEM TODAY (the owner: "how the end player will see them today to
understand where we are failing and what we can improve"): today's world, every default, clouds ON, six lit mountain stands of
B212 (m1032, m1034, m1036, m1038, m1044, m1030), the walker (2 m over the drawn ground, B226's eyes; all stood 2.0–2.3 m),
120 m, 2 km over the slope's foot 7 km back, 10 km 30 km back — 24 shots, every one whole by the client's counters, on the
owner's page (version 1794732196-4f9d). WORKS: the large forms from 2–10 km; the clouds and their shadows; a low sun. FAILS:
(1) one bare grey-beige colour everywhere, no plants (the cover law gives nought on these slopes; plant models a later step);
(2) the near ground smooth as dough, no boulders or scree (the 16 m ground the finest shape); (3) camouflage blotches of a
second material; (4) valleys filled with even small hills, no floor or river (the low-plain defect, D-TERRAIN-20); (5) the
layered rock's contour terraces (B226, the world move's column); (6) STARS IN THE DAYTIME SKY with the star 40–70° up (m1034,
m1038); (7) A STRAIGHT SHADOW EDGE across a slope at an 11° sun (m1030 at 2 km; the terrain shadows' reach suspected, unmeasured);
(8) some peaks near-perfect cones; (9) the capture's frames 60–320 ms with clouds against 25–90 ms without (not a clean reading).
A walker view turned round (looking out) per stand is queued with the graded front's ground views.
- 2026-11-15 (11:50) — THE CLOSE AND WALKER VIEWS, both sets done (renders only; slot 9 down, its lock released). THE
MOUNTAINS TURNED ROUND (six `_2m_out` walker views, 3° down): only the high range (m1032) opens on a vista, a long valley under
the peaks; the others stand in hollows. Two more failures: (10) A LAKE'S EDGE DRAWN AS A WALL OF VERTICAL STRIPES (m1032);
(11) THE ROCK SCANS' REPETITION VISIBLE a few metres off (feather flakes, leopard spots). THE GRADED FRONT'S STANDS at 200 m
and on foot in the three worlds (35 shots; today's newland 4 has no walker view, its 200 m shot was not whole), the doc
§10.5: close up the graded front's low land is STEEP ROCKY HILLS (fields of sharp knolls from 200 m; on foot grassy hillsides
with bare rock faces — platform 1 at +152 m reads as mountain country; only platform 2 at +24 m reads as a plain): the
fine-level defect of D-TERRAIN-20 where it is worst. The ring fill's platforms dead flat and drawn dry 0.1–1.5 m under the sea.
Today's newland 3 (a green steppe on foot) the most believable walker view. TWO DRAWING DEFECTS, straight lines by B233:
ROWS OF SMALL RECTANGULAR BLOCKS ON THE HORIZON over flat ground (cause unchecked), and A STRAIGHT-EDGED FRAME IN THE NEAR
WATER along the picture's left, right and bottom edges with the floor showing through in sharp-edged patches. Owner's page
version 1794739897-915c. NEXT by B252's order: law 4 with the storm waves and the graded front (with the fan's cure) on the
home planet; the drawing-only defects (stars by day, the straight shadow edge, the lake's edge, the horizon blocks, the
near-water frame, the blending) registered in D-TERRAIN-20, beside the order only on the owner's word.
- 2026-11-15 (afternoon) — RULING B253 ("Commit please. Fix the issues we found, then proceed with the agreed plan. For any
calculations use all cores / gpu resources"): committed `0ebbb6b`; B254 the future spaceport's site (`docs/design/owner_places.md`).
THE DRAWING FIXES, renders at the same poses before/after in today's world (owner's page version 1794746734-0eb6): STARS BY DAY
CURED (the eye's point threshold behind each star, `vd_client::eye_law`; Crumey 2014, Falchi et al. 2016, Darula et al. 2005;
the night unchanged); THE HORIZON'S BLOCKS CURED (a skirt's side from the surface's normals, not one folded waterline triangle);
THE NEAR WATER'S PATCHES CURED (no contact-shadow march on the sea); the heights' spread kept through the hex and plane mixes
(a fault; the blotches' look barely moved — their layout is the node's flat rock share placed by the scan's pattern, and on
the mountains the two rock kinds of B218's choice interleaved: options for the owner); THE STRAIGHT SHADOW EDGE not a drawing
fault (the cloud deck's flat interim top, B163); THE LAKE'S STRIPED WALL open (not the skirt). SPEED MEASURED: a frame 231 ms
with the clouds against 31 ms without at the same 2 km approach (one session): the clouds' cost a speed defect. THE LOW LAND'S
TWO CAUSES (D-TERRAIN-20; `docs/investigation/2026-11-15/lowland_fill_research.md`, `hillslope_creep_research.md`): depositional
plains get no laid ground at the fine levels — THE ALLUVIAL FILL benched (`fine::l1::solve_l1_fill`, the shard's
`VD_BENCH_FILL`; newland 4 under water 97 → 14 %); eroding low land is steep at 16 m by the erodibility counted twice (a slip
from B202, ×1.6–4.3 on hard rock), the rock law's cap lifting 35° to ~73° on low relief, and no creep below the channel heads —
THE CREEP and the read-back cured behind `VD_BENCH_HILLSLOPE=k|creep`; the bench's tiles keyed apart in the store, the
captures on a fresh tile cache (the player's disk cache keys tiles by world and law version, not by a bench switch). Renders
of both cures running (the delta world; today's world with the mountains as controls). The solve copy sums each stage's wall
time (`VD_BENCH_TIMES`): the graded front's run used ~2 of 10 cores. NEXT: the cures' renders for the owner's look; then
B252's order — law 4 with the storm waves and the graded front on all cores (queued after the renders). THE CURES' FIRST RENDERS (16:20): the
creep in today's world turns the spaceport's basin into a flat floor with a river, but flattens the mountains' crests and a
rolling upland (rates ~100× under Earth's), breaks the 16/128 m tie and shows dark rectangles — not adopted; the fill's
renders failed (its tiles had not arrived) and run again after the whole-planet run, which started at 16:18 on all 10 cores. THE WHOLE-PLANET RUN (B252's
next step: law 4 with the storm waves + the graded front with the fan's cure) DONE 18:49 in 2 h 31 min (the graded front alone
10 h 19 min; ~2.9 cores on average; the fans 3 179 s, the sweeps 2 497 s, the climate and budget 2 253 s): within 1 m of the sea
0.352 → 0.410 %, within 10 m 2.866 → 2.735 %, land 30.5 → 32.4 %, coast on kernel lines 6.1 → 6.5 % (chance 5.0), the highest
delta apex 2 115 → 775 m (the fan's cure works); `graded_front.md` §10.5b. The alluvial fill's second form (each node's level
on its own points, laid by the rows' Catmull–Rom: the first form's Gaussian-coupled offsets swung hundreds of metres) benched
sane (newland 4 a plain at a median 5 m, 6 % wet) and rendering.
- 2026-11-15 (evening) — THE FILL'S RENDERS FOUND TWO BENCH DEFECTS (B253). Four render sessions stood on the placeholder
ground: the fourth's first view waited 52 min with the planet's shard finishing NO 128 m tile (raw solves ~5 a minute, nothing
finished, nothing sent) while it logged ~95 000 lines a minute — lakes 7702325, 7719351, 7692577 … reopened ~1 600 times a
second. (1) THE BENCH'S BEDROCK CHANGED THE LAKES: the rows lowered by their fill left the water words standing over dry
nodes beside the lakes, so the fill's solve read lake nodes the shard's lake rounds (on the drawn rows) did not know; every
plain solve reopened them, the rounds never ran. CURED (`lowland_fill::bedrock_of`): a lake node keeps its lake's own law (no
fill; the bedrock view already takes its laid rock off, B122), a dry node's water word sinks with its row (every lake keeps its
nodes); the lakes' passes read the drawn rows under the fill (`cell_row`); the lakes' rounds solve on the filled ground the
final solve reads. (2) THE FILL OVERFILLED WHERE THE BEDROCK SINKS UNDER THE SEA: the solve holds land whose rows stand under
the sea's level near the sea (newland 1: rows −86 m, the solved bedrock 37 / 56 / 74 m), and the column's whole fill laid over
that put the ground at 170 / 216 / 268 m over a 56 m row. CURED: each filled node's volume keeps its drawn row's mean (the 8 km
world's mass; the column's fill wherever the solved bedrock stands at its rows). THE OFFLINE BENCH AFTER (heights P5/P50/P95 over
the sea, game → fill): newland 4 −10/−8/−2 m, 97 % under water → 2/4/5 m, dry; newland 2 22/45/74 m, 3.4 % over 5° → 41/47/53 m,
none; platform 2 10/17/28 → 13/19/22 m; newland 1 46/57/66 → 48/61/74 m; the controls (newland 3, platform 1) unchanged; a
fill tile 2.1–4.1 s against the game's 2.2–3.6 s. The fifth render session started 23:21.
- 2026-11-16 (night) — THE FILL RENDERED ON FINISHED GROUND (B253; the fifth session, `front_renders/chain10.sh`): all ten views
(newland 1–4, platform 2 at 200 m and on foot) stood on finished tiles (no placeholder piece; no lake reopened). Newland 4
(97 % under water in the game) and newland 2 (rocky 16 m hills) are flat plains; platform 2 flatter; newland 1 kept its hills
(CORRECTED in the next entry: hillier than without the fill); newland 3, the eroding control, unchanged. The
plains read uniform from 200 m (the near ground's spread 2–5 levels of 255), as the game's own flat ground does (platform 2 in
today's drawing the same): a cover and texture question, not the fill's. THEIR FLATNESS SHOWED A DRAWING DEFECT (B233, B58): a
river narrower than a cell drew as a STAIRCASE OF 16 m SQUARES (from afar 128 m ones) — each drawn place took the nearest
16 m sample's share (`fine::read::water_read`, the shore's read). CURED: the share read bilinearly between its four samples
(`fine::read::blend_wet`; the block read the same to the bit, test `a_block_of_the_shores_read_is_every_columns_own`); a
drawing read only — no solve reads the share, no stored tile moves. Also: the bench's bedrock keeps a sea node's water word
(the sea's level is the body's; the count names land nodes only); the solve copy's fans timed by their parts
(`VD_BENCH_TIMES`: waiting for a plan, planning again). QUEUED on slot 9: the control (the delta world without the fill, the
same client and poses), the river cure's pairs on the filled plains (both clients at 3 km), the lake's striped wall three ways
(as drawn / the old sheet / no water), the clouds' cost by pass (the GPU's clock, each march part dropped alone), and the plan's
latest world (law 4 with the storm waves) at the same poses.
- 2026-11-16 (morning) — THE FILL'S PAIRS ON THE OWNER'S PAGE (1794804249-6a96): the control (`chain11.sh`, the delta world
without the fill, the same client and poses) rendered all ten views on finished ground. Newland 4 from the sea to a dry plain,
newland 2's knolls and platform 2's dunes to flat plains (platform 2's river the staircase cured above), newland 3 the same from
200 m (on foot its grass patches turned to rock: the 16 m ground 1.3 m apart, the neighbours' lowered bedrock read by its
solve). ★ NEWLAND 1 HILLIER WITH THE FILL, A FAULT (`examples/lowland_fill`, its 3 × 3 nodes): the 128 m relief P5–P95
19 m (game) / 37 m (the bedrock solved alone) / 26 m (filled), the eye on foot 22 m lower; its column holds 141.7 m of fill,
its rows sink to −59…−150 m, the solve holds that dry bedrock at 37 / 56 / 74 m (it cannot stand dry land under its base
level, the sea), rougher than the game's, and the mean-keeping volume is then about nought — the fill buries nothing. The cure
(the buried relief's own base level, or the volume where the solve cannot lower the bedrock) is a design question before
the fill joins the world move (DEFERRED's low-land entry). THE STORED WORLD LOST TO THE SYSTEM'S TEMP CLEANER: macOS's
`dirhelper` (daily at 03:35 local) deletes what in the user's temp folder (`/var/folders/…/T`) nobody read for three days; it
emptied `vd-devcluster/realms/slot-8` (the renders' base store; a `cp -c` clone does not read its source). Rebuilt in three
minutes from `front_renders/today/world.art` (store-get of 2026-11-15) by `planet_stand store-put` + `store-wind` into
`~/Projects/my/voxeldust-bench/realm_base/slot-8`, outside every temp folder; the renders clone from there. The dev cluster's
own stores (`vd_bins::realm_store_dir`, beside the slot in `$TMPDIR`) are exposed the same way — REGISTERED, the owner's word
owed on moving them. THE FAR PLANETS' PAUSE NEVER MATCHED: the shard's log colours each field's name, so `pause_far.sh`'s
`reason=Some(AnotherBuild)` found nothing — every render session since chain 7 ran the far planets' whole-world solves beside
the home planet's tiles (part of the slow tiles). Cured (the reason's `Some(…)` alone, a never-solved and other-words body too);
the four far planets paused. The queue relaunched at 04:40 UTC. NEWLAND 1'S FAULT CURED ON THE BENCH: THE BURIED SURFACE'S
OWN BASE LEVEL (`fine::l1::fill_base_levels`) — the bedrock under a fill was graded to the base level of its own time, today's
less the accommodation its fill has filled, so each filled node's base level is lowered by its fill and the solve holds its
bedrock at its row; the 128 m heights P5 / P50 / P95 with the fill: newland 1 50 / 56 / 62 m (relief 12 m, was 26 m; the game
19 m), newland 2 41 / 47 / 53 m, newland 4 2 / 4 / 5 m (0.3 % under water), platform 2 12 / 19 / 24 m, newland 3 (no fill)
as the game's; a filled tile 2.4–17 s (was 2.4–3.7 s); renders queued (`chain17.sh`, the release shard rebuilt with
`render,dev-control` as before). THE BLOTCHES' LAYOUT BENCHED (`docs/investigation/2026-11-16/blotch_layout.md`,
`VD_BENCH_ECOTONE=placed`): each node's exposure placed on its 16 m cells in the soil potential's order, the amount kept to
one cell; renders queued (`chain16.sh`). THE RIVER CURE RENDERED (`chain12.sh`, ten views, page 1794808353-74db): the
staircase gone at 200 m, the edges smooth at 3 km, a sub-cell river a 16 m smudge right at the eye. TWO FAULTS FOUND BY IT:
(1) THE FILLED PLAINS' RIVERS FOLLOW THE LATTICE from 3 km (long straight stretches, right-angle turns) — MEASURED: a low
plain's drawn rows are whole-metre terraces (exact flats with 1 m steps along lattice lines, platform 2's 17 × 17 rows), and
the fill's top is their smooth surface, so its rivers trace the steps; the cure (the fill's top graded by its rivers' own law,
its node means kept) to design before the fill joins the move (DEFERRED's low-land entry). (2) The horizon's tiny blocks
(1–3 pixels) remain over flat plains on foot (DEFERRED (d) reopened in part). THE LAKE'S STRIPED WALL IS SKIRTS
(`chain13.sh`, `chain16.sh`, m1032 on foot): as drawn, with the old sheet and with the sea sheet off the walls stand; with no
skirts (`VD_TERRAIN_SKIRTS=0`, a new run switch) every wall goes, the long straight one too, and no hole shows; whether they
stand up (the roof rule at a shore) or hang down over a neighbour drawing the lake where this piece draws dry rim (W16)
renders next (`VD_TERRAIN_SKIRTS=down`, `chain16b.sh`) — THE WALLS STAY with every skirt down: they cover a real step
where the piece beyond the lake draws dry rim at its edge and its neighbour the lake's surface tens of metres lower (two rungs
disagreeing at a shore, against W16/B16); which piece is wrong is the next reading. THE BLOTCHES' FIRST PAIRS (`chain16.sh`)
say nothing: the mountain stands are near-whole bare rock or snow (mean difference 0.07–0.4 levels) and today's newland 2 is
sea; grassy places queued (`chain18.sh`). The owner's page 1794811721-f084. THE PLAN'S LATEST WORLD RENDERED (B252's order;
`chain15.sh`: `home_waves_front`, law 4 with the storm waves + the graded front, no fill, the delta world's control poses, ten
views on finished ground; page 1794817702-d1bc): the low land stands lower and plainer — newland 2 and platform 2 flat grassy
plains even without the fill (their ground 14 m and 8.5 m over the sea, against 59 m and 24 m in the delta world); newland 4
still sea, shallower; newland 1's hills deeper; newland 3 the same from 200 m (on foot its ground moved, +41 against +26 m);
no new drawing fault seen. Its 200 m views took 80 min of tile solves (the far planets paused). The lake's cure on test
(`VD_TERRAIN_MORPH_LAKE=1`: a dry vertex with no parent triangle within the reach, over the coarser rung's water, morphs onto
the parent's surface below it) and the morph tint (`VD_TERRAIN_MORPH_TINT=1`) RENDERED (`chain18.sh`): the cure removes the
long straight wall across the view, not the near lake's walls; the tint shows nothing at that distance; the 120 m view
without a lake unchanged. The near lake's walls need an instrument (each drawn edge's step to its neighbour, both rungs and
waters, the morph at the eye) before their cure. THE BLOTCHES' CURE RENDERED AT GRASSY PLACES (`chain18.sh`): it moves the
rock where a node's exposure is partial (the spaceport basin), nothing on the grassy hills — their flecks are the slope's own
rock, the shader's per-pixel `(S/S_c)²` (B75), scattered by the height blend; the owner's question on its layout (the blotch
note's options) on the page 1794819273-d628. RULING B255 (every terrain fix cured before the plan goes on; the clouds' cost
after the world move). THE FILLED PLAINS' LATTICE: the fill's top read by the domain's own Gaussian (`AlluvialFill::smooth`,
`VD_BENCH_FILL_SMOOTH=1`; the offsets read alike, no correction rounds) — the top-down maps (`examples/lowland_fill`,
`VD_FILL_MAP`) show the lattice's rectangles gone (curved divides); the five stands' heights within a few metres of the
Catmull–Rom's; renders queued with the buried base level and the river cure (`chain20.sh`, the superseded `chain17.sh`
cancelled). THE NEAR LAKE'S WALLS LOCATED (`chain19.sh`, hiding rungs 5–8): rungs 5 and under draw a large lake where rung 6
draws dry ground over it — two of the 16 m tile's mean levels disagree on the lake's extent. THE SLOPE RULE'S ROCK BY THE SOIL
LAW, option (a), on the bench (`VD_BENCH_SOIL_ROCK=1` with `VD_BENCH_ECOTONE=placed` and the shader's switch 524288: no rock by
the pixel's own slope; each node's bare cells the soil law's plus its placed exposure); renders queued (`chain21.sh`). THE
FILL CURED, RENDERED (`chain20.sh`: the buried base level + the smooth top + the river cure, twelve views on finished
ground; page 1794829040-ac4c): the plains' rivers wind from 3 km (no right-angle turn), newland 1 a grass plain with one
broad rise (its eye 55 m over the sea, the first fill's valley 34 m), the other places plains, newland 4 dry; the owner's
look at the plains owed. THE HORIZON'S BLOCKS (`chain22.sh`, with and without skirts): the larger dark blocks are skirts over
steps between pieces (the lake walls' family); the fine comb of 1–2 pixel ticks stays without skirts (another cause, the far
pieces' outline suspected). OPTION (a)'s FIRST RENDERS (`chain21.sh`) drew the class paint, not the textures — its switch
took bit 524288, already the kinds' false colour; they show option (a)'s classes all the same (platform 1's gentle hills all
cover, the basin's steep ground rock); the switch moved to bit 1048576 and the textured pairs rendered again (`chain23.sh`;
page 1794832655-bc85): the grassy hills lose their flecks, the basin's slopes show soil streaks, the far views under 1.5 % of
their pixels moved; the owner's call on the default. THE LAKE'S RUNGS: no rung-5/6 piece on the 128 m ground (the stamp's new
`coarse_per_rung`; `vdctl` rebuilt for the field) — the 16 m tile's own mean levels disagree on the lake. A READER DEFECT
CURED (`fine::tile::level_where_half`: a coarse copy's water level named where its majority is water, as its height's class
rule; it was named only where full, so a half-wet shore cell drew as a dry pit 25–65 m under the lake — 42 rung-6 cells in
one tile, 5 ordinary shore cells after); the near lake's walls still stand (`chain25.sh`) — their pieces take their water
elsewhere (the 128 m level's water by the read's fallback suspected); an instrument naming each piece's water source next.
THE PIECES' READOUT (`VD_TERRAIN_PIECE_PROBE`, `chain27.sh`): no piece within 3 km of the stand carries a water triangle — the
"lake" is drawn as ground (an ice-covered lake 1.4–1.6 km under the peak suspected), so the walls are rung 5's and rung 6's
GROUND disagreeing; the boundary vertices at the wall read next. THE VERTICES DUMPED (`chain28.sh`/`chain29.sh`): rungs 5
and 6 differ by up to 40–67 m on the steep range (median 5 m), the morph targets a median 3–4 m off the coarser vertices (the
worst on cliffs, where the bin test cannot decide) — the walls are the rung 5/6 step on steep ground the morph leaves open at
the pieces' boundary, seen against a flat surface; an exact instrument of the shared edge (both meshes at the eye's morph
weights) comes before the cure.
RULING B256 (the cures applied once all are cured; then the world move). THE CLOUDS' COST BY PASS (m1032 at 2 km, the GPU's clock, clean
re-runs): the clouds' pass 2.4 → 24.0 ms, the GPU's frame 25.2 → 46.8 ms; no part of the march dropped alone saves more than
~2 ms — the march itself at every marched texel (half the display each way, every frame); the cures all trade picture (a
checkerboard over frames reprojected by K4's motion, a coarser march, fewer steps), each to be measured by its picture and its
flights' ghosting first.
RULING B257 (one commit `7b160ae`; then the proper blending — every rung boundary closed exactly, no skirt and no rung change
seen). THE NEAR LAKE'S WALLS' CAUSE FOUND — NOT THE STEP BETWEEN RUNGS (the statement above refuted): a deeper sink shortened
the walls; only rung 6's skirts stood them; the probe picture read NOTHING drawn over the lake (the sky through a hole, the same
with the water off) and rung 6 alone the land at 10–12 km; rung 6's column over the lake never built. The descent's trace
(`chain38.sh`–`chain40.sh`): the column cleared the skyline and handed its ground to its four rung-5 children, all four judged
hidden by the wall of the coarsest column beside the eye (120 km across, its floor 15.5 km down), standing at −9.1° at its exit
100+ km out over a lake 5–11 km away at −13° to −16°. A WALL HIDES ONLY WHAT LIES PAST IT: the skyline now keeps each ray's walls
by their reach (`vd_client::skyline::Front`), a column judged only against the walls ending nearer than it (DEFERRED's
player-view defects (c)); renders before/after at six poses (`chain41.sh`). THE HORIZON'S COMB
FOUND AND CURED: not the terrain but the reconstruction's depth test (FSR 2.2's), which at a grazing horizon compared the
jittered nearest sample's depth with its neighbours' rebuilt depths and dropped the history every frame; it now reads the
current frame's depths at the same taps (`vd_client::reconstruction::current_depth`) — platform 2's horizon 0.221 → 0.088 px
column to column, newland 2's comb and far-sea blocks gone, other views within 0.03 % (`chain47.sh`). OPTION (a) THE
DEFAULT (B256: the cures the defaults): the slope's rock by the soil law (each node's exposure placed on its 16 m cells, the soil
law's bare cells, no rock by the pixel's own slope); one setting drives the client's texels and the shader; `VD_BENCH_ECOTONE=off`
the control; the far views unchanged at 10 and 30 km (`chain49.sh`); the far shares' fold of the soil law owed with the surface
plane.
 RULING B258 (commit `154a8314`, pushed; THE WORLD MOVE STARTS): S1's laws in the game's solve under the
fence — the sag and the margin, the freeboard's fixed point, the foredeep, the rivers' deposit, law 4 (the graded front, the storm
waves, the sink), the column — behind one word, off until GENERATOR 30; the sag and the foredeep bit for bit against the bench on
the home planet; the comparison on the wet moon running (DEFERRED D-TERRAIN-21).
 S1's PORT
VERIFIED (2026-11-17): exact against the bench for the sag, the margin, the foredeep, the deposit, the column and the graded front;
the storm waves within the bench's 32-bit rounding (the full history then diverges by the fans' sensitivity, B56's noise); the same
bytes on any core count; the one home planet solve with the generator-30 laws running (`s0f/front/home_gen30`).
 THE WORLD MOVE'S FIRST WORLD RENDERED (2026-11-17/18): the home planet solved once with
every generator-30 law in the game's code (7 434 s on 10 cores, 25 GB; land 33.22 %, the sea 2 859 m; the column 21.5 M
formations, no mismatch). Its first renders (`chain51.sh`) drew a range as a sea arm with needles at m1038: the alluvial fill read
every system's package down to ejecta as fill (55.8 % of the nodes, to 9.6 km), the raised sea floor's rock among them. THE FILL
READS THE LAND'S UNFOLDED FORMATIONS (the research's river, lake and basin packages; 12.0 %, to 4.2 km): m1038 an eroded range,
the river plains still filled (`chain53.sh`); every view again (`chain54.sh`) on the owner's page beside the previous worlds
(1794963780-ef38, newland 1 from 200 m retaken clean). OWED: the research's "uncut" (a young platform's formations fill, a
range's raised ones do not); the owner's look; then S2.
 S2 BUILT AND MAPPED (2026-11-18, ruling B259): the column's record per node in the row tile (`vd_terrain::structure`; the
store, the bench file, the client's tile cache; today's worlds byte for byte) and the outcrop rule (`structure::outcrop`). The
home planet solved again with the record (7 535 s, 10 cores, 25 GB): 89.5 MB coded, 41.3 KB a tile, one tile 1.8 MB (a basin of
up to 242 formations a node). THE MAPS at 300/150/50 km over ten places (`examples/outcrop_map.rs`) showed node squares, steps
and a checkerboard — FOUR DEFECTS OF THE RULE, cured (the design §4.1 step 2's second note): the contacts' ties with the ground
at the nodes (the signed pinch-out), the Catmull–Rom's ringing (the departures by the cubic B-spline), the dominant node's
system (the quintic vote over the 6 × 6 block) and the ages' stencil (the block), and a bare column's base in the air (its top
its ground). Fourteen tests pass. STRAIGHT LINES LEFT: the plates' great-circle boundaries (D4; m1030's range front cut where
the boundary rule switches its second-nearest site, B238 item 1) and thin layers' edges on dead-flat coastal plains at the 8 km
ground (S3's fine ground decides them). The owner's page 1794995590-c47f; B238's bench before S6 asked. NEXT: S3.

B260 — B238 BENCHED BESIDE S3 (2026-11-18, the owner: "bench B238's plate boundaries now please and proceed with the plan"):
G1–G3 BUILT in the game's crate behind the generator-30 word (`land::edges`, `land::PlateLaw`, `solve::Accommodation::edges`,
out in `GENERATOR_30`); under the old rule the game's land and belts match the untouched bench copies (today's world unmoved).
The home planet's first land under them: 22.3 % of the nodes read another plate across their boundary; land 28.83 → 28.87 %;
the belts' wedges kept on their own nearest edge 481 543 nodes (today 483 928); let to continue past the medial axis 1 788 051
(the wedge law's plateaus reach 3 500 km at the median — today's second-nearest regions were truncating them). G4 and G5
BUILT as a candidate (`land::curves`: the ridge–transform staircase, Jarrard's arcs; the design
`docs/investigation/2026-11-18/edge_curves_design.md`, three questions). S3 BUILT (`fine::rock`, `refine::Grounds`, the
contact rule on the record's columns; the outcrop rule's block split exact on S2's 30 maps), measured at the seam stand
168007. The home planet's G1–G3 solve and the renders (S3 alone, S3 + G1–G3, orbit / 60 km / 10 km and the usual stands)
running. `DEFERRED.md` D-TERRAIN-21 (S3), D-TERRAIN-22 (B238).
B262 (2026-11-18, "Perfect, report when you're done"): the contact rule leaves the game's solve (S3 measured: 3 of 4 16 m tiles
settle, the steps between tiles a third of today's, no walls on a lowland); the G1–G5 world solved (land 32.0 %), found with
13 254 nodes on another plate outside any lens (a staircase's bin plane past the pair's pole) — the LENS'S RULE cured it (a
point changes plate only within its curve's stray of the arc), the lookups pruned by the stray (the same answers, a test),
the belts' lookups on every core; the world solved again (queued). S4a BUILT (the record's bands drawn by the pixel's own
height; `docs/investigation/2026-11-18/s4_drawing_build.md`); renders queued: S2's world under S3, then with S4a, then the
corrected G1–G5 world, then the desert world's solve.

B263 — THE ROCK RECORD IN PARTS (2026-11-19, the owner: "Record in parts (Recommended)"): the S3 render run drew an OLDER stored
world — the record world's store-put had panicked on the TLV field cap (a deep basin's tile record 1.84 MB; 3.19 MB on the G1–G5
world; real data: a dry basin of 63 formations a node at the median, `examples/record_census.rs`) — and the render cluster's
`vd-shard` (2026-11-17) predated S2's read path and S3, so B260/B261's "S3" renders are VOID. CURED: the store keeps a big record
in parts (a round trip byte for byte); THE WIRE (minor 45, floor 45) ships EVERY tile's record in `BulkMsg::ArtifactRecordPart`s
after its rows, the head states `records`, the gateway and the client hold a tile only with its whole record (D-TERRAIN-21; the
targeted tests green). The G1–G5 home world solved (7 737 s on 10 cores, land 32.28 %, the sea 2 838.9 m, the record 87.0 MB;
the bench copy's CONTROL matches the game's land and belts). NEXT: the cluster and client rebuilt, the S4a check at m1034, then
the render sets — the G1–G5 world and the S2 world under S3 + S4a — against B259's.

2026-11-20 — B262's RENDERS ON TODAY'S CODE (client-b263, the cluster rebuilt): the S2 world (the rows of B259's) under S3 + S4a,
13 views against B259 (the owner's page, version 1795132886-bfc9): the mountains crisper (hard rock holds steep slopes), the low land
flatter (the record's soft sediment graded lower: newland4's 16 m ground 59 → 35 m over 16 km, the law's detail 1.5–2 → 0.7–1 m on
the bench), newland3's spiky low hills (B253's "low land drawn as hills") smoother, the filled plains unchanged; the owner's look on
the plains' flatness owed. DEFECTS FOUND: (1) a river drawn as DASHES on the flat plain at newland2 (the water only where the 16 m
ground's ~1 m undulations dip under its level); (2) the ground stands' eyes are absolute poses placed on B259's ground — under S3
newland3's eye stands 2.9 m under the drawn ground (an eye per world's own ground owed). The G1–G5 world's stands below 60 km
stand on unrelated ground (every node moved): only its high views compare; its two m1032 views got no artifact in an hour (the
cause open, the gateway log of that run lost; the S2 world's run serves normally). The capture script and the keep-alive vanished
from the scratchpad on 2026-11-19 ~23:46 (macOS's /tmp cleanup), so the S2 world's 10 km, 60 km and orbit views were lost and are
queued after the desert world's solve (running since 00:57).

B264 (2026-11-20, "Looks good, please commit. What's next?"): B238's G1–G5 join generator 30; the S3 + S4a look given; the S2 world's
belt 1 rendered whole on the paced delivery (no shed send); one local commit. NEXT: the river drawn as dashes (a live probe, then
the cure, B255), S4b and S4c, S5, then S6 (generator 30 with G1–G5, every first solve, the convergence gate and the pins on the
owner's word).

B265 (2026-11-21, "Agree with your recommendations"): the dashed river was the delivery's fault (cured by B263's pacing); S4b
parked (no pixel reads past its texel's contacts) and S4c's units prototype off (0.9 % of pixels at m1034: the soil hides the
rock). S5 BUILT, RENDERS OWED (`docs/investigation/2026-11-20/s5_far_view_build.md` §5): S5a the far shares' rock planes
(FAR_SHARES_VERSION 2, each land node's outcrop over its own ground, the land 92.7 → 78.6 % granite); S5b measured first — the
coarse pieces over the pyramid's ground drew rock from hundreds of metres under the surface (99.5 % wrong at rung 10, newland2),
cured by leaving those texels to their nodes' outcrop rock (1.8–3.6 %). NEXT: the renders, then S6.

B266 (2026-11-21, "Yes please, move the world now - I'd like to have the window look after the world is moved"): THE WORLD MOVES —
generator 30 with G1–G5 shipped (the versions in `docs/investigation/2026-11-21/s6_world_move_build.md`), the shard's solve now
storing the rock record (found missing at the flip), the fill from the record, the cap-rock bench retired. The home planet's
first solve started 09:55 UTC on slot 9 (the far planets paused); the owner's window look on it, then the convergence gate.
The S5 renders stopped after two 10 km views (today against S5: nearly the same, a shade warmer far ranges, no seam).

B266–B268 (2026-11-21/22): THE WORLD MOVED (generator 30 with G1–G5, the home planet's first solve 140 min, the record stored with
the world, the fill from it); the owner's window look given ("I looked great") after two defects found and worked round (the
hull standing 82 m over its drawn place — boarding failed; the paused far planets overloading the coordinator); the high views'
holes are the unsolved 128 m tiles (the advance held). The plan page "Terrain: What's Left" (five steps). NEXT: the convergence
gate, then the advance on all cores.

STEP 1 (2026-11-22/23, B268): THE CONVERGENCE GATE on generator 30 as shipped (`substance_bench gate`, the four cases one at a
time on all cores): n 414 passes 7 740 s, its twin 7 787 s, 2n 814 passes 44 758 s (5.8× n, not 2×; cause not read). 34 of 35
readings already pass whatever the last twin gives; plate 11's old plains swing between two states (210 / 300 / 301 m at n /
n-twin / 2n: the chaos noise, B56). 2n-twin 45 737 s, plate 11 at 273 m: THE GATE PASSES, 35 OF 35 READINGS (the nearest
margins plate 5's old plains −26.6 m of 43.7, plate 2's −6.8 m of 14.1). THE STAND'S CURE BUILT (DEFERRED: the realm keeps the
tiles under its parked children) and PROVED at the cluster's start: hull 32 stood on the 8 km rows at 6 347 856.6 m, lowered
0.6 s later with no viewer to 6 347 774.4 m. THE WORLD SOLVES' HOLD BUILT (`VD_WORLD_SOLVES=held`, DEFERRED: the paused shards):
the four far planets with ground start no solve and keep running. `store_prune`: nothing to prune (17.2 GB, both live words
only). THE ADVANCE BEGAN 2026-11-23 20:38 UTC on 10 threads: 53 674 tiles, anchored at the kept hull's tile.
S4d's drawing half built beside the advance (the bed table and the shaders' bed path retired, the ladder head kept; the
render owed after the advance); `sediment_m` and the province word stay until the next generator change (the solves read them).
STEP 2's BASELINE (the clouds' cost on the moved world, 2026-11-23, beside the advance — the GPU idle, CPU only; m1032's 2 km pose,
6 279 m over the moved ground, a broken cumulus deck over three quarters of the screen; `front_renders/cost_g30.sh`, `cost_g30b.sh`,
client-g30, `VD_GPU_CLOCK=passes`, the medians): the GPU's frame 19.5 ms clouds off, 74.5 on (55 ms the clouds, against 22 ms on
16 November's world and pose); the stamps now book the march before the main pass. SPLIT: the shadow maps alone (no cloud drawn,
shadows kept) 22.0 ms, so ~2.5 ms; the near march alone 74.7 (the far field nothing here); the sun's short march dropped 60.0
(~14.5 ms); the ground's light dropped 72.6 (~2); the detail noise dropped 73.0 (~1.5). THE VIEW'S MARCH ~50 ms, ~35 of it the
march's own samples. A repeat read 227 ms with every pass inflated (pre 41, air 14: the GPU shared with something else) — one
reading is not a number; each cut is judged on repeated pairs. NEXT: the cuts that keep the picture, each by its GPU time and its
picture pair.
S4d PROVED: client-step2a (S4d's shaders) compiles every pipeline (none failed) and its clouds-off picture stands within 0.16
levels of client-g30's (max 8, 0.008 % past two: a login's own noise). THE MARCH'S STEPS (view 14, `VD_CLOUDS_DEBUG=14`, bench
only): from 6.3 km most of a ray's steps cross the GAP over the low layer, 50–100 m apiece, each reading the layers' heights —
the first cut to price (`VD_CLOUDS_COST=gapjump`, bench only: every gap crossed in one step, unsafe where the heights change).
NOT PRICED: beside the advance the GPU's readings swing 72 → 225 ms for the same default (the prepass 2 → 157 ms, the air's
tables 7 → 48: the machine hot under hours of the advance on every core), and two captures of one default differ 15 levels in
the mean (the clouds drift between logins). Step 2's timings and pairs wait for a quiet machine, the clouds' clock held, both
sides in pairs alternated.
THE ADVANCE DONE 2026-11-24 ~06:07 UTC: all 53 674 land and shallow 128 m tiles of the home planet in 9.5 h on 10 threads (the
plan's ESTIMATE 26–53 h; the first ~1 000 read from the store, the captures' views served first beside it), no error; the store
file 17.2 GB as before (the advance drops each block's raws once its finished tiles are done); the disk 15–19 GB free through
the night (Time Machine's hourly local snapshots hold the rewritten pages). NEXT: the high views' renders (S5's pairs at 10 km,
60 km and orbit; the holes gone, B125), then the far planets' first solves one at a time (`VD_WORLD_SOLVES=<seed>`).
B269 (2026-11-24): the far planets' solves PARKED, the far copies stand. THE HIGH VIEWS (`s5_moved.sh`, 18 captures): all complete,
the orbit's far ring too (B125 met by the advance); a first visit near the ground still solves its whole tiles on demand
(8–14 min at 60 km; 1.5–3.5 min again); the provinces' path within 0.04–0.21 levels of the rock planes. m1030 and m1036 are
no longer mountain stands on the moved world (G1–G5 moved the belts: m1030's 10 km view is a plain where a snowy range stood),
the mountain stands owed a new pick by the rule. S5c BUILT (the provinces' planes, `VD_FAR_ROCK`, the draws' province word
retired; `FAR_SHARES_VERSION` 3). Found beside: two float-fence errors in `land/curves.rs`' tests (clippy on vd-terrain's tests,
since d90adb25), owed before the base freeze's gate.
S5c PROVED in the game: the far shares re-folded at version 3 at the shard's start (38.5 s, 2.94 MB) and the orbit and 60 km
views over m1032 with client-s5c differ from the morning's only in the ridges' shading (the sun 50.9° → 56.2° between the
sessions; the coast, the lakes, the rock's colour unchanged). STEP 2 ON THE QUIET MACHINE (`cost_q1.sh`: the clouds held —
`VD_CLOUDS_SECONDS`, `VD_CLOUDS_TIME_RATE=0`, `VD_CLOUDS_SEASON` —, alternated, client-s5c): the GPU's frame 16.3 ms clouds off,
48.7 / 48.1 / 48.2 ms on (the clouds ~32 ms at this held instant); the gaps crossed in one step 43.3 ms (two more runs inflated
in passes the clouds never touch, the prepass 65 ms: discarded), so the gaps' stepping ~5 ms (~15 %); the gap jump's picture
0.04–0.06 levels from the default, as two defaults differ (0.06–0.07). THE METHOD: the clouds held, a quiet machine, repeated
alternated runs, a run discarded when an untouched pass inflates. NEXT: the in-layer steps priced the same way (the clear steps
between clouds, the lit steps' short march toward the sun), then the cuts that keep the picture.
STEP 2's ROUND 2 (`cost_q2.sh`, the clouds held at 1 000 000 s — which proved a CLEAR sky over the pose): the default 49.5 / 47.6
ms, the sun's short march dropped 44.5 / 46.7, the detail noise dropped 46.8 / 46.4, the gaps jumped 42.3 / 42.7 — every picture
within the defaults' own 0.05–0.07 levels: A CLEAR SKY COST THE MARCH ~32 ms, its steps through empty layers at full price.
THE FIRST EXACT CUT BUILT — NO COVERAGE, NO CLOUD (`clouds_march.wesl`: a layer's density is the weather remapped from
`1 − coverage·h`, the weather at most one, so with every layer's coverage nought the step is empty whatever the weather holds; the
coverage is read first and the weather's placement and texture reads skipped there — the same samples). MEASURED (`cost_q3.sh`,
client-s5c against client-step2c, alternated, held 0 s cloudy and 1 000 000 s clear; two inflated "before" runs discarded): CLEAR
45.4 → 32.2 / 32.4 ms (the clouds ~32 → ~16 ms), the pictures 0.04–0.05 levels apart against 0.06 between one client's own runs;
CLOUDY (a full cumulus deck) 66.4 → 67.4 / 67.0 ms (no gain: every step holds coverage), 0.46–0.51 apart against 0.57–0.58. The
sun's short march keeps its reads (its media sample under a far weight reads the shape's table at nought, not proved nought).
NEXT: under a deck (~50 ms of clouds) the steps between the clouds and the lit steps.
UNDER THE DECK PRICED (`cost_q4.sh`, held 0 s): the default ~67 ms; the sun's short march dropped 54.2 / 54.9 (~13 ms); the
detail noise dropped 70.4 / 69.6 and the ground's light dropped 67.3 (nothing); the gaps jumped 99.8 / 99.3 (SLOWER: the gaps'
stepping grows the step the layer then takes). The picture without the sun's march 1.2 levels from the default against 0.5–0.6
between two runs (the turrets' self-shadow softer in the crop). THE MILDER TRIMS (`cost_q5.sh`, the march on): one sample toward
the sun 62.7 / 62.0 against 67.1 (~5 ms) at 0.55–0.61 levels (within the runs' own 0.57: invisible); the step 1.5× 61.6 (~5.5 ms)
at 1.10 levels. RULING B270 (the owner on the crop: "I don't see the difference … cut the cost right away, but please make is
configurable"): THE SUN'S SHORT MARCH OFF BY DEFAULT, `VD_CLOUDS_SUN_MARCH=1` restores it (client-b270). CHECKED (`b270_check.sh`,
`b270_split.sh`): over the deck from 2 km 57.6 / 55.4 against 66.5 (~10 ms), on foot at the owner's stand 52.9 against 59.1 (~6 ms;
the near march alone 51.1 against 59.4; no cloud drawn 28.8 / 28.7). A FIRST CAPTURE AFTER A POSE CHANGE IS NOT A READING (the
terrain's builders still at work: two on-foot runs read 173 ms right after the 2 km pose) — pairs at one pose only. Found beside:
the owner's stand's sky reads mauve overhead, bluer toward the horizon, with the star 60° up — with the clouds off entirely
too (`stand_sky_clouds0`), so the air's own; the client's haze is the charter's fixed Earth placeholder (no dust by place), so
REFUTED by the owner ("I think you appeared inside the hull"): account 1000's pose is the boarding spawn INSIDE hull 32 (the capture's
frame `ShipLocal`); the planet's own realm draws a deep blue sky (`newland1_200m_sky_planet`). NOT A DEFECT (the owner: "the hull
is half transparent, so all ok"): the mauve is the sky through the hull's tinted shell. The "on foot" cost pairs above were taken
inside the hull (the clouds drawn the same).
STEP 2 FINISHED (B271): THE CHECKERBOARD built behind `VD_CLOUDS_CHECKER=1` (off by default until the owner's look): one texel
of every 2 × 2 block marched a frame in turn, the march LAUNCHED ON A QUARTER GRID (one thread a block: the full grid's idle lanes
held each group to its slowest — that first build saved ~4 ms), the resolve reading only this frame's marched texels (the motion
from the 3 × 3's, the clip box from the 5 × 5's) and blending a marched texel by `1 − 0.9⁴` (0.34). MEASURED under the held deck at
m1032's 2 km pose (`cost_q9.sh`, alternated; one inflated run discarded): the default 54.7 / 55.6 ms on the GPU, 68.7 / 67.0 wall;
the checkerboard 28.1 / 28.8 ms, 38.5 / 33.0 wall — the clouds ~39 → ~12 ms. Its still picture 0.90–0.92 levels from the default,
its own two runs 1.04 apart against the default's 0.51 (a little more grain); the cloud edges clean in a 1.5 rad/s turn
(`pairs_g30far/checker_turn06_default_left.mp4`, `checker_turn15_default_left.mp4`, `checker_still_crop.png`). THE INFLATED
READINGS (a third of all runs: the prepass and the main stamp swell, the wall time with them) strike any client; every number
above is a pair of runs.
STEP 3 BEGUN (B272 the checkerboard on by default; B273 the textures from the owner's NatureManufacture packs, no full test
sets): THE LOOK STANDS by the law (`examples/look_stands.rs`: the far shares' widest all-land cell of each plant form, 500 km
apart; `front_renders/look_stands.txt`, `look_poses.py`, `labels_look.txt`): conifer ×2, broad-leaved ×2, grass ×2, scrub ×2,
tundra ×2, desert ×1 (its best cell 7/255: the planet ~2 % desert), no all-land cell with lying snow (the crags stand in).
THE PACKS INVENTORIED (`scratch_2026-11/nm_inventory/`): 58 terrain layers — litters, needles, mosses, heather, grasses, soils,
17 sands, clay and sand cliffs, algae — and NO snow, glacier ice, basalt, granite, limestone, salt or lichen (named to the owner
to buy; CC0/CGAxis stand-ins in the library meanwhile). THE IMPORT: nine layers extracted (`nm/layers/`), each split into the
importer's five maps and tiled 2 × 2 to 4096 px (`nm/scans/`, the source `nm` in `vd-surface-import`); BUILT30 = built29's 53
layers less its two CC0 mosses plus the packs' two broad-leaf litters, two needle litters, two mosses (`plant_wet`) and the
heather (`plant_tundra`), with the heights' distributions. THE PAIRS on foot (`look_pairs.sh`, built29 against built30, six
stands): the moss and the heather change a little; THE LITTERS DRAW NOTHING YET — the floor's kinds take a share only under
the bench's floor switch (`substance.rs`: `plants` none by default, so `floor` nought), the floor's litter law (B230) owed.
broadleaf2's capture was the night side (the star −21.5°). NEXT: the floor's litter law (Olson's steady state on the climate's
litterfall and decay), then the snow's holding law (SnowSlide on the climate bucket's snow), then the moss under conifers.
B274 BUILT (the owner: "Yes: floor everywhere now"): `CoverClimate::floor` (the floor's laws on a forest node: its kept trees,
green share, AET = the row's rain less its runoff, the moss's light) drawn in place of the forests' leaf-green kinds near
(`NodeDraw::Land::floor`) and far (the far shares' three FLOOR planes, version 4, 3.18 MB coded against 2.94); `VD_FOREST_FLOOR=0`
the control at every rung. PAIRS (`floor_pairs.sh`, built30, green left / floor right in `pairs_g30far/floor_*.png`): on foot the
conifers' floor olive-brown (needles and moss, the camouflage blotches gone), the broad-leaved floor a tan leaf carpet (15–28 levels
from the green); at 60 km and orbit over m1032 0.15–0.27 levels (little forest there). FOUND: from 350 m over look_conifer1 THE
FINE GROUND IS A FIELD OF GREY CONES (`conifer1_high_crop.png`; ~100–200 m tall, rock on every slope, both drawings alike — the
shape, not the floor): the same pose read smooth olive hills before its fine tiles loaded (rough 880); cause not read (the 128 m
law's slopes on this plateau, the rock envelope's teeth (B208/B209), or the 16 m level) — the owner's word owed on its order.
THE CONES MEASURED (`planet_stand tile-look`, new: one tile solved by the game's tile law on the moved world `g30/world.art`,
its relief, slopes, rows and side view; `scratchpad/cones/`): look_conifer1's tile (NegY, 136, 98) is a crystalline-basement
plateau 1 526–2 698 m over the sea, relief p50 124 m in 1 km windows and 305 m in 5 km, slopes p50 12.3°, p90 25.8°, p99 33.2°
(0.4 % past 35°), its last round at the 180-pass bound (B229's non-convergence) — a dissected upland on Earth's scale, NOT steep
cones. The window's cones are (1) THE CRESTS — V-shaped, no convex soil-mantled hilltop (no creep rounding in the 128 m law's
form here, to be read in the code), which from 350 m reads as cones, and (2) THE GREY — the node's own bare share (the soil law's
balance on this plateau), not the pixel's slope rock (`VD_SURFACE_PARTS_OFF=1048576` leaves it grey; the slope law paints 15 %
at 26° with S_c 1.25). NEXT: the bare share's numbers at this tile's nodes and the 128 m law's hillslope term, then a cure by law.
B275 (the owner: "Bench the creep law now"): THE NODE LAW at the tile's 64 nodes says soil (63 young, 1 soil; U/P₀ p50 0.12, p90
0.37) — not bare. THE CREEP BENCHED (`fine::l1::Creep`, `solve_l1_creep`, BENCH ONLY — a domain option, the game's solve unchanged:
each fine round's slope held under the slope at which Roering et al. 1999's nonlinear creep, κ 0.003 m²/yr, ρr/ρs 2, S_c 1.25 — the
soil law's Oregon calibration — carries `E·(ρr/ρs)·A/w`): slopes p50 12.3° → 7.8°, p90 25.8° → 19.3°, over 20° 24.4 → 8.8 %,
relief 1 km p50 124 → 103 m, 5 km 305 → 288 m (`scratchpad/cones/creep_pair.png`, side views at 2 km). THE GREY IS NOT BARE ROCK:
the soil rule's bare cells on the 128 m raster read 0.0 % with and without creep — the crests' grey from 350 m is most likely the
young soil's stony scans (built30's `soil_young`: Ground109, rocks_ground_05) between the floor's kinds, or the floor not reaching
the far texels there; to be read in the game. NEXT: the game's renders with creep need the shard's tile solve behind a bench switch
(its tiles keyed apart); and the grey's kind read in the window.
THE GREY READ IN THE WINDOW (the kinds' paint, the bench's switch 524288, the litters and the rock given their own colours): the
crests are ROCK, the hollows the floor's moss — and the rock is the 16 m level's: THE 16 m LEVEL MAKES THE KNIFE-EDGES. `planet_stand
l2` (now honouring `VD_BENCH_HILLSLOPE`) at the conifer stand's tile 3,136,98: today's 16 m ground adds ~100 m of relief a km over
the 128 m curve (1 km windows p50 262 against 165 m), 43.6 % of its links over 35°, 30.7 % over 45°, 8.5 % over 63°, the steepest
77°; with B253's read-back (`k`) alone 49.4 / 31.8 / 3.5 %; with the creep (`creep` = read-back + Roering's creep below the channel
head, Oregon's κ) 0.49 / 0.008 / 0 %, the steepest 52°, the 16 m ground the 128 m curve's within 0.6 m a cell (the law's detail
1–2 m), relief 171 m — ROUNDED HILLS (`scratchpad/l2creep/creep16_bench.png`). At the mountain stand (tile 3,103,26, the crag of
5 444 m): relief unchanged (1 km p50 731 → 732 m), over 35° 26.9 → 25.0 %, over 45° 8.6 → 4.5 %, over 63° 1.40 → 0.03 % (the
needles gone), the mountain's look kept (`scratchpad/l2mtn/mtn_creep_bench.png`); its tile 33 → 75 s. THE 15 NOVEMBER VERDICT
("flattens the mountains' crests") NOT REPEATED here. In the game (the shard under `VD_BENCH_HILLSLOPE=creep`, its 16 m tiles keyed
apart): the conifer stand's cones become smooth rolling hills; the in-game pair at the same sun next for the owner's look.
THE GAME'S PAIR AT THE SAME SUN (24°, the cluster's uptime matched; `pairs_g30far/creep16_game.png`): today's grey cones against
dark rolling ground (the moss's low albedo under a high sun shows the 128 m hills faintly from 350 m). B276 (the owner: "Adopt at
16 m (Recommended)"): THE CREEP AND THE READ-BACK ARE THE GAME'S 16 m SOLVE (`refine::HILLSLOPE_GAME`, `L2_VERSION` 12;
`VD_BENCH_HILLSLOPE=off` the control); only the 16 m tiles move. NEXT: the cluster on the new solve, the conifer and mountain
stands again in the game; then Step 3a's rest (moss tier 1; the snow's holding law — the home planet holds no all-land snow
cell, so the snow law is judged on its few high crags).
THE FIRST b276 CAPTURES were the client's DISK CACHE: the capture client predated L2_VERSION 12, so it named the old 16 m word
and drew the old tiles (the cones); the client rebuilt (`client-b276`), the stands captured again. THE STORE'S TIE MEASURED
(`planet_stand tie`, the cluster down): the one creep 16 m tile under the second conifer stand folds onto its 128 m tile within
0.8 m median (relief 69.2 against 69.9 m) — no broken tie. ★ A DEFECT FOUND, OLDER THAN B276 (the same in the 24 November
capture `look_conifer2_high_g30look`): A WALL — at the second conifer stand node (994, 827)'s 128 m ground is a flat plain at
1.8 km over the sea (the alluvial fill's top, no standing water) with a mass of the eroded bedrock rising 0.4–1.1 km out of it
inside 512 m (2.2–2.9 km), drawn from 6 km as a vertical wall with a straight end; the fill's top is laid so each node keeps its
row's mean (`fine::l1::AlluvialFill`), so where the bedrock's relief stands over it the plain sits under the row and the bedrock
stands as walls. Registered for the owner with the stands' pictures.
B276's targeted tests (`vd-terrain` `fine::refine`, `fine::l2`, `fine::tile`, release): 20 passed (the wet moon's 16 m tile
on the creep solve among them; 62 min beside the cluster's solves).
THE LOOK STANDS ON THE CREEP SOLVE (`client-b276`, built30; `pairs_g30far/b276/sheet_*.png`): the thirteen high views and their
views on foot (each from its b276 stamp, 2 m over the creep ground); broadleaf2, scrub1 and scrub2 stood on the NIGHT SIDE at the
capture (the star 14–25° under the horizon: black, retaken when lit); mtn1's pose (the crag's row height + 300 m) stood 195 m
INSIDE its 128 m ground — a second view 600 m over the drawn ground. ★ THE WALLS MEASURED (`planet_stand tie` on the store, the
cluster down; `tile-look … rule|game` on the bench): 128 m single-cell steps of 0.9–1.5 km (~85°) — at mtn2 node (1076, 124)
2.5 % of links over 60°, the largest step 1 476 m; at conifer2 node (994, 827) 2.8 %, 898 m. TWO CAUSES: (1) THE MOUNTAIN TILE
(3,134,15): the bench's plain 128 m solve already leaves a 1 336 m step (0.057 % of the tile's links over 60°; every round at its
pass bound, never settled — a B93-type defect), the game's rule and fill 1 616 m; (2) THE CONIFER TILE (3,124,103): the bench's
game solve with the fill but no lake rounds has none (largest step 237 m), the stored tile 898 m — the lakes' rounds (a lake's
level or a delta in the final solve) make it. For the owner with the sheets.
B277 (the owner: "Cure both now" / "Bare steep faces" / "Commit now"; committed `b0ccce42`). THE WALLS' FIRST CAUSE NARROWED on the
bench (`tile-look` modes on the mountain tile 3,134,15, inside the tile's own square): plain 0.059 % of links over 60° (982 m), the
game's outlet rule (Deltas) 0.077 % (1 766 m, ground at 6.3–6.9 km over the sea against rows at most 4 450 m), the bedrock alone
0.022 % (1 046 m), THE FILL WITHOUT THE DELTAS RULE 0.015 % (553 m, the stored wall's place smooth), the game's 0.150 % (1 616 m);
the tile holds NO lake node, so the rule's other parts (not the deltas' rock) make them — a read-only investigation finds the
mechanism. THE SNOW'S HOLDING LAW BUILT in the drawing (`ladder_fade.wesl` `snow_held_share`: SnowSlide's exponential reading
`120·e^(−0.12θ)` m, the 5 cm floor, Helbig 2015's `tanh(1.30·HS/σ)`, `σ = HS^0.549·μ^0.309`, `μ = tan θ/√2`); over the line the
bare remainder shows its rock and cover as without snow. It holds MORE snow on steep faces than today's stand-in (the soil's angle:
0.36 at 45°, none past 51°; the law 0.80 / 0.39 / 0.24 at 45° / 60° / 75°). The mountain pairs (today's client against the law's,
one session) next.
THE FIRST PAIR SHOWED NOTHING (0.18 levels apart): the client's DRAWN SNOW LINE stood at 5 182 / 16 053 / 20 571 m over the
ladder at the equator, 45° and the pole — exactly the climate law with A SEA SHARE OF NOUGHT (`planet_stand snow-share`: 0.675 gives
5 182 / 6 523 / 7 093 m); the mountain stands stood under it, their white another kind. THE CAUSE: B22 (2026-09-28) stopped the
pyramid's water words ("no column reads them") but `vd_client::surface::wet_share_of` read them for the snow line — since then every
level arrives without them and the line has drawn continental seasons. CURED with no new data: a level with no water words counts
the blocks whose mean stands under the sea's level (0.677 against the words' 0.676 on the moved world; a unit case). The pairs
again (today's client against the law's with the cure).
THE WALLS' MECHANISM (a read-only investigation with bench-only instrumentation in `fine/l1.rs`, `VD_L1_TRACE`/`VD_L1_DUMP`/
`VD_L1_EIKONAL`/`VD_L1_KFIX`, inert unset): NOT the deltas — the 128 m solve never settles on these tiles in ANY mode (every round at
180, node means moving 450–560 m a round), and `integrate` holds a point at tan 35° over ITS OWN RECEIVER only, the tree rebuilt
every second round: two branches drift apart across a divide and stand as a wall no link reads (900–46 000 links over 60° in every
round, none of them a point to its own receiver; the 6 658 m point drains south-west at ~tan 35° while its northern neighbour
stands at 4 813 m; 7 363 receivers change when the tree is rebuilt on the final heights). The rule's only difference on the
mountain tile is its 14 rim exits' bases (`exits_at_bed`); the erodibility read at each point's last height (B202) keeps the
rounds swinging (read at the 8 km surface the rule mode settles at round 162 but keeps a 1 284 m step). THE PROTOTYPE CURE — each
round's heights the LEAST-HEIGHT STEADY STATE (each point at the least of its neighbours' heights plus its own slope over that
link, the outlets at their base, a priority walk from the outlets, ties by index): the same joint law and threshold, the drainage
consistent with the heights inside the round, no point over ANY neighbour by more than its slope — links over 60° 0.000 % in
every mode on both tiles (the largest step 112–125 m), the mountain's relief kept (1 km p50 594 → 588 m), its highest ground
6 916 → 5 550 m in the rule mode, ~1.5× a tile; the rounds still end at their bound (the erodibility read's cycle, B229/B231,
its own cure). Side views `scratchpad/m/walls_pairs.png`. The conifer tile's stored wall comes with the lakes' settled levels
(the bench has none; `delta_fans` the likely maker) — measured after the cure is in the game.
B278 item 1 — THE CURE BENCHED WIDER (`scratchpad/wallsbench/`, the game's way: the fill and the game's rule; the prototype's walk
now pins every point the round's tree pins, as `integrate` does): eight tiles — both mountain crags, both conifer stands, the
broad-leaved, the grass by the sea, the tundra and the desert. Links over 60° inside each tile's own square → 0.000 % on all (before
0.024 / 0.150 / 0 / 0 / 0 / 0.033 / 0 / 0 %), the largest step 1 049 / 1 616 / 131 / 237 / 18 / 1 071 / 204 / 242 m → 121 / 125 /
104 / 112 / 12 / 141 / 108 / 124 m; slopes' p50 and p99 within a degree except the second conifer tile (p50 0.9 → 8.8°: its bedrock
stands out of the fill's plain more); a tile 2–2.6× as long beside the cluster (10 → 25 s). THE GRASS STAND'S COAST MOVES: 32 515 of
its raster's cells turn from shallow sea floor to land — the old solve held those coastal nodes' 128 m ground 180–210 m UNDER their
8 km rows (rows 68–151 m over the sea, means −181 to −208 m: land drawn as sea); the cure brings the means to 26–72 m, toward the
world's own coast. The node rises still run away (u to 3 783) and the rounds still end at their bound — registered beside it.
B279 BUILT. (1) THE LEAST-HEIGHT ROUNDS (`fine::l1::least_heights`, no bench switch; the tree's integration removed;
FINE_VERSION 18): the built solve reads as the bench's (the mountain tile 0.000 % over 60°, the largest step 125 m; the coastal
141 m); the agent's instrumentation kept aside (`scratchpad/l1.rs.agent_bench`), not in the tree. (2) THE SNOW'S EDGE
(`vd_client::surface::snow_edge_row` → the band table's row after the snow line's, `ladder_fade.wesl` `snow_line_at`): each
facet's line moved by `A·(B̄(facet) − B̄(flat))` — Giesen & Oerlemans 2012's `(1−α)τ_b/(cΓ)` (c 10, τ 0.5, α 0.7, Γ the climate's
lapse), the direct beam's share by Erbs, Klein & Duffie 1982 at τ (1 − 0.659), the day's bracket over the summer half-year's two
quarter-midpoint declinations on the facet's equivalent latitude (Lee 1962, `sin φ' = n·P`) within the real horizon's and the
facet's hour angles; the pixel's own height over the ladder against it, the step over its footprint; the sun's and the waves'
rows one later in the table. The cluster restarted on both; the wall stands and the edge pairs captured next.
THE FIRST B279 CAPTURES STOOD ON THE OLD SHARD: the launcher builds only a missing binary, and the server binaries were not
rebuilt after the 128 m change — both walls as before (the shard loaded the old word's raw tiles); rebuilt and captured again.
THE SNOW EDGE'S FIRST PAIRS (the line by latitude against each facet's own, the same ground and sun): the mountains 2.7 km over the
line unchanged (0.11–0.21 levels); the far range across the tundra its line moved (up, its face turned one way) but STILL LEVEL along
that face — the facing alone moves a whole face together. THE PARTIAL BAND ADDED (B279 item 2's Helbig band): the depth over a
facet's line the lesser of its hold and `G·(z − z_line)`, `G = c·Γ·(year/2)/(ρ_s·L_f)` (Giesen's c and the climate's Γ over the
melt half-year; L_f 333.55 kJ/kg; ρ_s Sturm et al. 2010's alpine season-end 597.5 kg/m³ — ~0.5 m of snow a 100 m on an Earth
year), the share Helbig's `tanh(1.30·HS/σ)` — the textures' own heights lay a thin share as patches; the edge row's last word
carries `G`.
★ A CACHE HOLE FOUND (2026-11-25): the player's disk cache files tiles under the words THE CLIENT computes, not the word the
shard's tile states — the first B279 run's old shard (FINE 17) sent its tiles to the FINE-18 client, which filed them under its
FINE-18 folder and read them back as current at the next login (the old walls drawn on the new solve). Harmless when client and
shard agree (the game's case); a robustness defect registered: the cache should key a tile by the word its record states and refuse
a mismatch. The poisoned folder removed; the walls captured again on a clean cache.
B279's targeted tests (`vd-terrain` `fine::l1`, `fine::tile`, release; 84 min beside the cluster): 9 passed, 1 failed — the wet
moon's end-to-end tile test's LAST PIN (the tile its rule picks, `(NegX, 7, 2)` since generator 27), chosen from the moon's 8 km
world alone before any 128 m solve: a stale pin since the world moved (generator 30), not the least-height solve — every assertion
before it held on the new solve (each round within its passes, the fine rounds within their bound, every raster cell held).
Registered; the pin is the owner's to re-record at the next gate.
B279 IN THE GAME (the rebuilt shard, FINE 18; captures waiting until at most 60 pieces stand on the rows): THE WALLS GONE at both
stands — the second conifer stand's 1 km wall over the fill's plain now a dissected range with ridges and valleys (the eye 357 m
over the new ground against 529 m: the bedrock the old solve buried under the plain stands), the second mountain's wall a snow-
covered massif with a natural summit (`pairs_g30far/walls_*_game.png`; the "before" the b276 captures, another sun). THE SNOW EDGE,
one client both sides (`VD_SNOW_EDGE=0` the control): the mountains far over the line unchanged (0.13 levels); the far range across
the tundra — 1 050 of its pieces still on the 8 km rows, its 128 m tiles not yet solved by the advance — its lower edge moved and
slightly toothed but STILL NEAR-LEVEL: the facing moves a whole face together, the band's patches fall under a pixel at 30 km, and
the rows' ground holds no gully to dip into. A cluster's first start on FINE 18 solves ~55 tiles a minute's hour (65 s a tile on ten
threads); the advance runs on.
B279–B280 COMMITTED (`80a44592`). B280's GULLY SNOW BENCHED (`planet_stand snow-gully`, `scratchpad/gully/`): SnowSlide's down-slope
deposit on the two mountain tiles solved the game's way — over the line (the tile's middle latitude; the facet's sun left out) one
year's residual `G·(z − line)`, from the highest cell down a cell steeper than 25° keeps its hold and passes the surplus to its
lower neighbours by their drop on the snow's surface, under the line a deposit stays where deeper than `G·(line − z)`; the share by
Helbig. Cells over half snow UNDER the line 0 → 3 038 of 361 728 (3,134,15; the line 3 305 m over the sea) and 0 → 4 946 of 237 579
(3,103,26); from above the snow already follows the line's contour, which winds with the ground — seen side-on a contour is one
height, so a straight band; the routing adds tongues down the valley floors under the big faces (modest: the paper's split by drop
spreads the surplus, it does not channel it).
B281 BUILT (the owner: "Build it, judge after advance"): `vd_client::snow_deposit` — each held 128 m tile's DEPOSIT PLANE (its
heights and a 32-cell halo, 4 km; the line at the tile's middle latitude; SnowSlide's routing as benched; each cell's Helbig share of
the snow lasting under the line), kept per ground, realm, tile and line (as the wet index's planes, `crate::wet`); the lane states
each realm's line and gain to the node book (`NodeBook::set_snow`); a material texel's mean share over its footprint, sixteen steps,
rides the written byte's free bits over the life form (rungs to the 128 m level's top); the shader (`snow_deposit_at`, bilinear over
four texels) lays it where the line's own snow is less. No data crosses. A far piece reads it only where its whole 128 m tile is held
(the far copies hold no level 0) — the far ranges after the advance and their own tiles' arrival. Unit tests: a face over the line
feeds its gully below it; the hold and the share by their laws.
B281 IN THE GAME (poses 400 m over the bench's strongest deposits on the second mountain's tile, `gully_poses.py`; one client
without and one with): THE FIRST FORM (a texel's mean SHARE, each 128 m cell read flat) drew 128 m blocks and diamonds — refused
(B233); NOW the texel carries the routed DEPTH read bilinearly and each pixel keeps the snow where it passes the melt at ITS OWN
height (`lasting = D − G·(line − z)`): most of the edge follows the ground (the deposit's tongues, the band's patches), but one
deposit region still ends straight — the diagnosis (the bench's switch 4194304: red the depth, green written, blue under the line)
shows the field smooth, the straight run its own outline along the 128 m raster (the routing's eight neighbours on a near-planar
slope). The far ranges unchanged until their whole 128 m tiles are held. `pairs_g30far/gully_sheet.png`.
B282 BUILT (the grid lean's cure): (1) the split to the lower neighbours by Quinn et al. 1991's `tan β·L` (a split by the drop
alone sends twice a side's share down the corners); (2) a lower cell's snow surface counts only the snow its slope holds — the
surplus still to pass on was read as standing snow and pushed the stream sideways (a plane at 60° falling 30° off the grid: the
wetted outline's lean 37.8° → 30.2°, the test `a_plane_carries_its_flow_down_its_own_fall_line`); (3) where the client holds
the 16 m ground (rungs 0–6) the 128 m routed snow is routed again down the 16 m ground round each 16 m tile (`fine_plane`, a
1 km halo); (4) the texel carries each place's EXTRA over its own year's residual and the drawing adds it to the pixel's own
`G·(z − line)` (the line's law the case of no extra; the earlier form lowered a sunny face's line by its flat-line residual).
IN THE GAME (`pairs_g30far/gully3_sheet.png`): the deposit's edge no longer runs along the 128 m grid — the gully under the rib
a tongue, the right-hand field's edge a smooth curve; the down-valley view unchanged. OPEN: the right-hand field is a sheet ~1 km
wide (the diagnosis: a broad smooth extra) — the 128 m pass's multiple-flow dispersion widens a stream down an even slope, and
the 16 m ground there holds no hollows to gather it.
B283: ACCEPTED AS IT STANDS ("Accept as it stands"), committed; the sheet REGISTERED (a less spreading 128 m routing, D∞ of
Tarboton 1997, the road if the far ranges show it); judged again on the far ranges after the advance.
B284 (2026-11-25): STEP 3a closed as far as it goes without the owner; THE BUY LIST GIVEN (CGAxis: Snow 6633, Rough Rock 83 32
with lichen, Dark Grey Rock With Moss 6109; no salt flat or lichen mat there; the 9 November purchase already holds the rocks
and the ice). THE LICHEN STUDY (`docs/investigation/2026-11-25/lichen_sources.md`): no published law gives wet days from
monthly totals (the generators take them as input); the rock lichens' share closes as LiBry's cover averaged over one surface
cycle (Porada 2013; no spin-up) with the wet share an OWNER'S CHOICE — (a) the `P/PET` ceiling from held fields, (b) Raggio
2017's regression (paywalled, reads a derived humidity), (c) a rain-event law in the climate (a generator change); the tundra
mat stays one kind (no published lichen/moss split on held fields); LiBry's parameter tables read before any build.
STEP 3b's FIRST TRY (the owner: "Conifer trees"): the Mountain Trees pack's `Fir_06_Forest` (19.6 m, crown ~8 m; LOD0–3
7 115 / 2 826 / 1 639 / 631 triangles, a crossed-plane far form in the pack's own asset) extracted alone
(`nm_extract.py`, streaming the package through the system's gzip) to `voxeldust-assets/nm/trees/`, converted by Blender
(`fir_convert.py`: the pack's Unity maps repacked for glTF — occlusion, roughness = 1 − smoothness, metallic — at 2 048 px,
the pack's readme's own advice) to `nm/trees/glb/fir_06_forest_lod0..3.gltf` with shared textures (101 MB). The pack: the
Asset Store EULA; its wind shaders (Unity Companion License) not used. THE TRY (`client-render::try_trees`, `VD_TREES=<dir>`,
off by default, client-only): on the eye's realm, a tree in each 8 m chart cell within 400 m where the node's cover law names
conifer forest (its share the chance), on the drawn ground at rung 0, hashed place and turn; LOD by distance; the engine's
standard material (needles alpha-masked, two-sided). Interims named in the module (the spacing, one species and size, the
node's cover, no far form).
THE TRY IN THE GAME (`pairs_g30far/trees_sheet.png`; new poses 2 m and 25 m over each conifer stand's own 16 m ground,
`tree_poses.py` — the old ground poses stood 1.4 m and 168 m UNDER the ground the least-height solve now draws): ~8 800 firs
within 400 m at each stand (the node's cover conifer); on foot a forest of trunks with the crowns above and their shadows on
the floor; from 25 m a closed canopy — EVEN, ONE SPECIES, ONE SIZE (a plantation's look: the try's interims) — ENDING IN A HARD
EDGE at 400 m where the ground's far canopy colour (brown-olive) stands: the far form must be the trees' own fold (B227). THE
COST: the frame 102–126 ms without, 209–233 ms with (26 000 separate parts, no instancing of levels, no far form).
B285 → THE FOREST DESIGN (`docs/investigation/2026-11-25/forest_by_law_design.md`, revision 2): the sources
(`forest_sources.md`), two reviews (`forest_by_law_review_A_rules.md`: the server could not compute the client's ecotone path,
the far fold inexact, V10's "No impostors" against the crossed plane; `forest_by_law_review_B_technical.md`: child entities
re-propagate each frame, the ground under a tree morphs in the shader, the asset scale — REFUTED by the accessors, LOD0 19.63 m,
the node's leftover 0.001 scale to remove) answered in revision 2: the trees one function in `vd-terrain` with a byte gate, a
tree only with its 16 m tile, the crown cover from the cover share over the variant's baked nadir coverage (Boolean λ), the
canopy term from baked per-variant tables folded linearly, the handover splitting density, R-15's fold beyond, per-piece
instance buffers whose feet follow the ground's morph. LiBry's tables read (`lichen_sources.md` §6: `c̄` closed form checked;
`x_Aspec` 0.3–240 m²/kg C, no `c0` published; LiBry has no η — our linear form is its light-limited branch; one named strategy
to choose). The owner's six questions owed.
B286 (the forest design's rulings) → T0 BEGUN. THE TRY'S COST SPLIT (`cost_trees.sh`, unpaced, the GPU's passes clocked, the
walker's pose at the first conifer stand, alternated twice): the cost is the GPU's — the frame's GPU time ~32 → ~179 ms, the
one geometry pass (prepass) ~21 → ~151 ms, the main pass ~1.6 → ~19 ms; the wall time follows the GPU. The cause read:
~26 000 alpha-masked foliage parts at LOD0–3 by the try's own distances with 4 096² textures WITHOUT MIPS (Bevy's PNG loader
makes one level) — the first cures the design names (§4.4: textures through `vd-surface-import`, coverage-keeping alpha mips;
the pack's own switch points; the per-piece pass). THE ASSET: `fir_convert.py` fixed (needles alpha MASK, bark one-sided) and
`gltf_unit_fix.py` drops the exporter's leftover 0.001 node scale (`nm/trees/glb2`).
THE COST'S CAUSE MEASURED (`cost_trees2.sh`, `cost_trees3.sh`, each alternated twice, GPU ms): no trees ~32; the fixed asset
at 2 048 px 165–183, at 512 px 161–169 (NOT the textures); every tree at LOD3 (~5.5 M against ~9 M triangles) ~154 (NOT the
triangles); a 150 m reach (1 440 trees, a sixth) ~129 (NOT the count). THE COST IS THE FOLIAGE'S OVERDRAW NEAR THE EYE: the
engine's one geometry pass shades every masked needle layer in full (a discard turns off the early depth test). The design's
own pass (§4.1, B286 item 2) carries the standard cure: an alpha-tested DEPTH-ONLY pass for the foliage, then the G-buffer pass
at depth EQUAL with no discard — the overdraw paid only in the cheap pass. THE SOURCES READ FOR T0 (`forest_sources.md` §8):
Klein's `P − PET` in mm/yr with Hargreaves PET; Jucker S4's boreal crowns 6.1–7.1 m at 20 m; LPJ-GUESS's drought word lower =
more tolerant; old growth 316–665 stems/ha (q ≈ 1.31 a 5 cm class, Fraver 2008 + Gove 2017), 34–59 % of Reineke's maximum;
SNAGS CORRECTED to ~6.8 % of live stems (Fraver: 42 % of the dead stand). Folded into the design (revision 2.1, §7b).
T0's LAW BUILT (`vd_terrain::forest`, under the float fence, 3 unit tests; the bench `examples/forest_bench.rs` on a
copy-on-write clone of the home store taken with the cluster down, deleted after): Klein's mean canopy height on `P − PET`,
LPJ-GUESS's stem, Jucker S4's crown, the Boolean canopy count from the cover share, Fraver's old-growth curve beneath, the snags,
the species by LPJ-GUESS 3.0's European limits and — where they fail (Europe's limits, the planet's own climate) — the cover
law's own BIOME1 conifer type (boreal evergreen → spruce, cool-temperate → fir, the larch a named gap). THE HOME PLANET
(`scratchpad/forest_t0/home_census.txt`): the conifer form 1.13 % of the land; a stand on 63.6 % of it (the rest bare ground: the
cover's share nought); spruce 74.6 %, fir 18.2 %, pine 7.2 % of the stands; the cover share 0.8 throughout; the canopy 17.6 / 18.5
/ 20.2 m (p10 / median / p90), stem ~32 cm, crown ~6.3 m; canopy trees ~540/ha, stems ≥ 5 cm ~970/ha (ABOVE natural old growth's
300–700: Klein's MEAN height counts disturbed stands, so the canopy reads young and small-crowned — a reading for the owner), basal
area ~45 m²/ha (inside 30–55), Reineke's reading ~0.6 (the band's top), snags ~66/ha; no stand outside Klein's domain. The other
two bodies' stores hold no generator-30 world (their solves parked, B269): T0 on the home planet only.
THE STAND'S COVER CURED: the first form tiled the share with the CANOPY's crowns alone and added the trees beneath on top (their
crowns counted twice); now EVERY CROWN TILES THE COVER (the Boolean union of the canopy's and the trees' beneath, each its own
Jucker crown on its Korf height). THE HOME PLANET AGAIN: canopy trees 377 / 483 / 604 per ha, stems ≥ 5 cm 711 / 869 / 1 091,
basal area 36.9 / 40.6 / 51.9 m²/ha, Reineke's reading 0.5 / 0.5 / 0.7, snags ~59/ha — basal area and Reineke inside natural old
growth; the stem count over the 300–700 band only by its threshold (the measured stands count from 8–10 cm: ≥ 10 cm ~690 by the
same curve, the band's upper edge). T0 CLOSES on the home planet; T1 next (the placement in `vd-terrain`, then the drawing).
T1a — THE PLACEMENT IN THE GENERATOR (`vd_terrain::forest`): the trees' point level (the hashed Matérn II points at the 2 m
rung, their own salt byte), each kept point a tree with its stand's chance (the weighted mean of the four nodes' stems over a
kept point's area: the cell's `π·r²` over Matérn's `1 − e^(−4)` kept a cell), the tree taking ONE of the four stands by its own
draw on their weights (a stand's edge a mixing over the nodes' spacing, never a line), its size by that stand's curve, dead by
the snags' share, its turn its own draw; `nodes_around` (the four nodes round a cell, the artifact's own face walk) and
`node_stand`. TESTS (4, release): the same trees twice, a rectangle split in two the same trees, the density the stand's within
its noise, the canopy's share. THE ASSETS: the pack's five firs converted (`fir_01_plant` 5.5 m, `fir_02_small` 6.8, `fir_03_medium`
11.7, `fir_06_forest` 19.6, `fir_08_dead_forest` 17.3; `nm/trees/glb2`, shared textures, 132 MB; an over-wide extraction's 782 MB
removed again). THE TRY ON THE LAW (`try_trees`, `VD_TREES`): each tree the variant nearest its law height scaled to it exactly
(B286 item 4), the dead as the dead fir. PICTURES (`pairs_g30far/trees_law_sheet.png`, the first try left, the law right; on foot
with the capture's own clearing `VD_TREES_CLEAR_M=6`, never the law's): ~12 500 trees within 400 m at each stand (about 1 450 plant,
2 500 small, 2 300 medium, 7 400 forest, 1 000 dead at the first) — on foot a dense, dark old-growth interior (trunks of every size,
young firs between), from 25 m a closed, mixed canopy at the law's ~18–19 m heights; the 400 m edge stays (the try draws no far
fold). THE FOREST'S INTERIOR READS VERY DARK (the engine's sun shadow and no light through or between the needles — T1's material).
THE COST: ~640 ms a frame at 37 000 parts (the engine's per-part path; T1's own pass is the cure).
B287 → T1 BEGUN. THE COST'S MAIN CAUSE FOUND: the trees' textures held ONE level (Bevy's PNG loader makes no mips), so every far
needle sampled the full 2 048–4 096 px image — the same forest at the 25 m pose: GPU ~436–472 ms (the one geometry pass and the
forward path alike, `cost_trees4.sh`) → ~144–148 ms with a full mip chain (`ktx2_mips.py`: box mips in linear light, the needles'
alpha-test COVERAGE kept at every level, Castaño 2010; uncompressed RGBA8 KTX2; `nm/trees/glb3`), the picture the same
(`pairs_g30far/trees_mips.png`); the rest (~115 ms in the geometry pass) the foliage's overdraw — the own pass's depth-first cure.
B288 (THE KINDS): the packs' pines converted (`tree_convert.py`, the generic converter reading each material from the pack,
`nm_materials.py`: forest pines 16.4 / 21.9 / 24.8 / 27.1 m, the dead pine 24.1, dwarf pines 1.0 / 1.75 / 2.46 m) and the Forest
pack's beeches (3.3 sapling / 9.9 / 15.2 / 21.1 / 22.9 / 22.3 m). THE MIX RESEARCHED (`forest_sources.md` §9): no published closed
mix; derived from LPJ-GUESS's own establishment `est_max·e^(α_r(1−1/F))` under the floor's light F and its background survival
(a mean life 0.469·L) by Horn's replacement chain `π_j = R_j·τ_j/ΣR_k·τ_k`; THE HOME PLANET'S FORESTS ARE MOSTLY BROAD-LEAVED
(34–46 % of the land against the conifers' 1.1 %): beech, fir–beech and spruce–fir–beech mixes are most of the variety; Jucker S4's
beech row α 0.694, β 0.730 (crowns 1.6–1.9× the conifers'); the beech stand reads sparse under today's crown cover (0.5–0.6 of
Uholka's 435 stems/ha) until the crowns' own coverage is baked from the asset.
THE MIX BUILT (`vd_terrain::forest`): beech joins (LPJ-GUESS's limits, Jucker's beech row as `Zone::Broadleaf`), each species
with its shade group's establishment and its longevity; `mix` — every species that passes takes `π_j = R_j·τ_j / Σ R_k·τ_k`
(saplings under the floor's light `1 − c`, gated by `parff_min` on the growing season's PAR; the mean life 0.469·L), else the
cover law's kept BIOME1 types (boreal → spruce, cool-temperate conifer → fir, temperate summergreen → beech); the stand's
crowns the mix's; each tree draws its kind; broad-leaved nodes take stands too. TESTS 5 (the mix: spruce/fir/beech 37/26/37 %
under a closed canopy, pine shaded out; in the open pine the largest, 44 %). THE TRY BY KIND: the firs draw spruce and fir, the
forest pines pine, the beeches beech; each kind's own dead tree its snags (beech none yet). THE TEXTURES: every tree texture a
mip chain (`nm/trees/glb2`, KTX2, 1.5 GB). THE HOME PLANET'S CENSUS (`forest_t0/mix_census.txt`): the forest forms 18.4 % of the
land; a stand on 51.1 % of it — the other 40.8 % keep only tree types THE PACKS LACK (the warm-temperate and tropical
broad-leaved: drawn as nothing, a gap for the owner); of the trees 66.7 % spruce, 27.0 % beech, 5.5 % fir, 0.8 % pine; mixed
stands 25.4 %; the conifer stands pure spruce (too cold for beech, too shaded for pine — as Fraver's 94 % spruce); the strongest
mixed stands spruce–fir–beech 37/26/37 % near 70° S (`STAND` lines). THE DISK: 9.3 GB free during the advance — the worktree's
unused `target/debug` (22 GB) deleted, and the home store's old fine versions pruned (`store_prune`: 36.5 → 8.6 GB, the fresh file
read back equal, 134 964 rows; the backup deleted after the fresh store served a login).
THE KINDS IN THE GAME (`pairs_g30far/trees_kinds_sheet.png`, `client-b288`, the mip-mapped library): the first conifer stand
pure spruce at 25 m; the mixed spruce–fir–beech stand (node 8 362 028, ~70° S) at 25 m — the beeches' lighter crowns among the
firs — and on foot (beech leaves overhead, a smooth beech trunk with its root flare among the fir trunks). A defect cured on the
way: the beech's leaf texture `T_beech_atlas_BC v2` (a space, `%20` in the glTF) was left a PNG reference after the KTX2 pass and
the beeches drew as bare trunks — renamed, the references patched, `ktx2_mips.py` now decodes URIs and writes names without
spaces. THE PACKS' TREES INVENTORIED: firs, forest/dwarf/beach pines, beech, the Coast pack's dry oak (9), shrubs (grey willow,
maple bush, hazel, sea buckthorn, beach rose); NONE for the tropical or warm evergreen broad-leaved forests (the 40.8 % gap) —
THE OWNER BOUGHT "Jungle - Tropical vegetation" (Unity Asset Store, 2026-11-26), its download owed in Unity's Package Manager.
THE WARM FORESTS' OAK (B289, `client-b289`): `vd_terrain::forest::Species::HolmOak` — LPJ-GUESS 3.0's Que_ile (Tc 3–7 °C, Tw ≥ 5,
GDD5 ≥ 1 800, drought 0.10, the intermediate shade group, 350 yr; `forest_sources.md` §9.5) for BIOME1's warm-temperate
evergreen tree; the mix keeps its four strongest kinds, renormalised; a test (beech holds the wet closed stand, holm oak the dry
one, the kept type past holm oak's limit). The Coast pack's nine dry oaks (6.2–8.7 m, 6–12 k triangles) converted with their
HDRP materials (`nm_materials.py` reads `_BaseColorMap`/`_NormalMap`/`_MaskMap` too; `tree_convert.py` treats "branches" as
foliage), KTX2 with mips (`glb2/`, 1.9 GB). The census: stands on 83.0 % of the forested land (51.1 % before), holm oak leading
38.4 %. The first oak captures fell on the planet's night side (67° N in polar night, 88.6° E past the terminator); the pine
stand from 250 m showed no trees (the 400 m try reach under the frame) — `forest_bench` lists stands inside `VD_STAND_WINDOW`,
the poses stand on the ground the first captures measured, 30 m over it.
THE THREE STANDS FROM 30 m (`pairs_g30far/trees_low_sheet.jpg`, `client-b289`, poses on the measured ground): the mixed
spruce–fir–beech stand a closed canopy; the pine plateau tall straight stems with snags; the holm oak coast thin, nearly leafless
poles (the dry oak scaled from 6–9 m to the law's height) over the bare soil its low green share leaves — B290: kept for now, a
better evergreen oak a later look (REGISTERED).
THE FOREST'S EDGE (the owner, 2026-11-26: "is the distribution believable? So we don't have a strait line where forest or
vegetation starts? It should be very natural. We also will add more plants, rocks later"): TODAY each tree draws its stand from
the four 8 km nodes round it by their bilinear weights, a node with no stand counting as none — so a forest thins linearly over
~8 km in the nodes' squares, and the ground's floor is laid out by the same nodes (`crate::ecotone::Mode::Placed`, today's
plants): no hard line, but no edge that follows the ground's height, slope or water either (B233). THE CURE BUILT (client-b291,
behind the ground's own switch): `vd_client::ecotone::FOREST_CHANCE` — the per-cell law's (B241) share of the outcomes in which a
cell is a forest, one more slot of each node's table — and `Field::forest_at`, read at a tree's own point between the 16 m (else
128 m) cells' interpolated fields; `vd_terrain::forest::Edge::Cells` — the point's chance the stands' own stems (the mean over the
nodes that hold one) times the cell's forest chance (a test: half-way to a forestless node, the nodes give half the stems, the
cells the whole stand where the cell is forest, none where not). The trees take the cells exactly when the ground's plants do
(`VD_BENCH_ECOTONE=sharp|spread`), so the floor and the trees are one field; later plants and rocks read the same field.
Renders at two edge stands by the nodes and by the cells (`b291_run.sh`).
THE EDGES RENDERED (B291–B292; poses in the far south's polar day, `home-planet-daylight` noted): at a spruce treeline (72.9° S,
`pairs_g30far/edge_sheet.jpg`) the nodes draw an even carpet; the cells (`VD_BENCH_ECOTONE=spread`, its floor) draw forest
patches on the hollows and slopes with meadow between and the litter under the trees — the owner: "I like both … patchy goes into
a very concentrated forest". THEN MEASURED: inside the mixed beech stand the cells open the closed forest onto a grassy slope
(`interior_stand_beech_8362028.png`); `spread-today-alpha` (today's extent) draws the carpet again — the patches are the soil's
water, not the height; the ecotone bench's `planet` mode: BIOME1's α by each node's bucket moves 11.6 % of the soil-mantled land,
the broad-leaved forest 17.0 → 6.4 % (conifer 0.76 → 0.38 %); its listed forest CORES near a margin (`STAND Core`, the row's
height over the radius) read as open woodland under the cells at 75° S (`core_sheet.jpg`), and on that flat lowland the cells'
mosaic shows the 16 m grid (straight bands and right angles: the soil plane's 16 m cells — the hillslope law's depth and the
single-flow channels' river share — bilinear between cells and sharpened by the threshold; a B233 defect). B292: a canopy-cover
law researched at source first (`docs/investigation/2026-11-26/canopy_cover_sources.md`, an agent), benched against these views.
T1a — THE TREES' OWN BATCHED PASS BUILT (`crate::tree_pass`, `tree_pass.wesl`, under `VD_TREE_PASS=1`): one instanced draw per
mesh part of a variant's level (the instances a second vertex buffer stepped per instance, the placement against the eye a
uniform with last frame's), as Bevy 0.20's non-mesh phase items into the view's depth prepass (the cutout's discard and the
motion), the G-buffer (depth EQUAL, no discard: the ground's measured +9.4 ms lesson) and every directional cascade; lit by the
ground's deferred light. FIRST LOOK (`treepass_first.png`, the treeline at 150 m): the same trees, patches and shadows as the
try's entities; two cures on the way — last frame's clip place by the UNJITTERED matrix (the ground's rule), the textures at the
view's mip bias (the reconstruction's sharper level); one startup panic cured (the extraction plug-in requires the sync component
itself). OPEN: wgpu warns the position lacks `@invariant` (the source has it; the WESL path drops it) — no speckle seen; the cost
not yet measured; no culling (every batch in every cascade); the try's 1 km reach still a round edge.
T1a's COST (the mixed beech stand 30 m over its ground, 400 m of trees, unpaced, the GPU clocked; `cost_t1a…f.sh`): no trees
26 ms of GPU; the try's entities 75–78; the batched pass first 110 (no culling: every batch in every view and cascade) → 89
(per 128 m tile, frustum-culled for every view and cascade; the foliage ONCE in the G-buffer with its discard — depth first,
`VD_TREE_DEPTH_FIRST=1`, did not pay: its prepass alone 77 ms; one placement a frame, the looks' groups shared, the phases by
difference) → 81 (tiles by the level: 16 / 32 / 64 / 128 m). Split: its view's trees ~14 ms, its shadows ~41 (without them
40 ms); anisotropy 1 or 8 no change. The reading (`T1a: the trees' batches in each view`): the main view 874 of 3 093
batches, the cascades 698 / 1 978 / 3 069 / 3 093 — the outer cascades hold the whole reach, as the engine's own casters do.
OPEN (registered): each tree only in the cascades its shadow can reach (its bound swept along the star's direction against
each cascade's slice), a coarser level for the far cascades, the CPU step (~150 ms against the entities' ~110 with 3 093
batches: the extraction and the frustum tests each frame) — T1b, after the canopy law's bench (B292).
THE CANOPY LAW BENCHED (B292–B294): step 1 — `vd_terrain::substance::ecotone::root_zone_mm` (Wang-Erlandsson et al. 2016: the
dry season's largest deficit, Gumbel at the kinds' NAMED return periods 2 / 20 / 60 yr; a test) — the ecotone bench's planet
census: the forest 17.8 % today → 6.7 % on the regolith's water → 9.7 % with the trees on their root zone. Step 2 — the client's
`VD_BENCH_ECOTONE=canopy` (`vd_client::ecotone::Mode::Canopy`): each place's share Cai's green share at its own air under its rain
plus the run-on of Quinn's multiple-flow upslope area (`runon_cells`, a 64-cell halo), times the years its air lets a tree stand;
a stand on every node the air allows (`Field::water_stand`; the first form gated the stand on the root zone's α and left 94 % of
the nodes round a treeline without one — the forest ended along the node grid); the trees re-tiled at each point's share
(`ln(1 − c)/ln(1 − c̄)`, `forest::tree_at` no longer clamps a share past one); the ground's litter under the same share.
RESULT (`canopy_sheet.jpg`, `eco_canopy/canopy_vs_today.jpg`): a flat 0.82–0.85 at the treeline, a wet grassland and the beech
stand (the share at its light limit; the run-on changes nothing there) — closed forest on 51.3 % of the land, open woodland
48.3 %, open land 0.43 %: Cai's share is the WHOLE green cover. B294: Walter's two layers researched (an agent,
`docs/investigation/2026-11-26/two_layer_sources.md`), then benched. The bench's costs: a high view's canopy texels build a
run-on plane per tile (a 3 km view ~15 min to settle) — a bench's price, not the game's.
WALTER'S TWO LAYERS BENCHED (B294; the study `docs/investigation/2026-11-26/two_layer_sources.md`, an agent): the laws in
`vd_terrain` — `substance::fapar_parts` (Cai's green with its water limit W and light limit L), `ecotone::green_parts_at`,
`ecotone::deep_share` (the two-bucket cascade: the topsoil `0.15·min(z, 0.61 m)` — Jackson 1996's grass profile, NAMED — fills
first, its excess feeds the deep layer `S_R − W₁`, the year stepped till it repeats; `φ₂ = E₂/(E₁ + E₂)`), `ecotone::tree_share`
(`max(φ₂, (W − L)/(W − G·L))`: Walter's water term and the light's surplus, continuous); a test. THE PLANET (the ecotone bench's
census, `forest_t0/eco_walter/walter_vs_today.jpg`): W/L under 1 on 60.9 % of the land, 1–1.8 on 27.3 %, over 1.8 on 11.8 %; the
trees' canopy closed (≥ 0.68) 14.5 % (today's forest 17.8 %; B293's whole-green reading 51.3 %), open woodland 47.3 %, open
38.2 %, the mean 0.278 — closed forest on the wet coasts, the islands and the eastern range, thinning inland into woodland,
savanna and open interiors, no line. The client's canopy mode (client-b294) now reads Walter's split at each place (its topsoil
from the 16 m capacity plane, its run-on, the node's root zone; the cascade cached by node, topsoil, water and air) and each
node's stand at its own tree canopy; renders at the six poses (`b294b_run.sh`).
THE TWO-LAYER RENDERS AND THE SEED SHADOWS (B294–B295): Walter's split at the six poses (`walter_sheet.jpg`): the treeline,
the lowland core and the WETTEST grassland closed (0.70–0.85: they lie in the light-limited 12 % — the grassland was chosen by
its highest α, the wrong pick for a grassland), a savanna at 62.9° S (the bench's `STAND Savanna`, canopy 0.161) sparse low
trees at an EVEN density (0.161 at every point: on flat land neither the topsoil nor the run-on changes). No node passed the
bench's "margin" rule (a node at 0.3–0.5 between a closed and an open neighbour): between 8 km nodes the canopy changes gently,
the thickening a gradient over tens of km. B295: the clumping study (`docs/investigation/2026-11-26/clumping_sources.md`, an
agent: Bullock et al. 2017's kernels by dispersal mode read at source) — BUILT in `vd_terrain::forest`: `seed_shadow_sigma_m`
(wind-dispersed conifers `0.67·H`, beech 9.59 m, holm oak 4.19 m, NAMED; over √(2 ln 2)), `canopy_parent` (each canopy tree by
its own draw, index 7, at the canopy trees' density there), `trees_in`'s `clump` (two passes: the parents over the rectangle and
a margin of three of the widest shadows, bucketed by 16 cells; each tree's share times `Σ k_σ(d)/(κ·0.98889)`, cut at 3σ — mean
one by Campbell's theorem; tests: the count kept within a quarter, the same trees across a split), `cluster_intensity` (the same
field on a parents' level, a test of its mean). A fault cured on the way: the try's search square took a face's edge as 2·R·π/2,
so it searched half its reach. Renders: the savanna without and with the clumping, the closed core with it (`b295_run.sh`).
THE CANOPY ADOPTED (B296–B297): the young trees round their parents (`forest::tree_layered`: the canopy and the trees beneath on
one draw; `trees_in`'s three passes); the close views (`clump_close_sheet.jpg`) — groups and glades; ADOPTED as the default:
`vd_client::ecotone::canopy_on` (Walter's two layers for the plants, the floor and the trees' share beside the rock's placing of
B256; `VD_CANOPY=0` the control), the trees clumped by default (`VD_TREE_CLUMP=0`). THE COST MEASURED (no trees, unpaced, the
settle time / the GPU frame): the beech stand at 30 m 107 s / 25.4 ms with `VD_CANOPY=0`; the canopy as first built 322 s /
26.6 ms; with Cai's green cached by node, air and water and the run-on on the 16 m ground alone 256 s; with each node's open
form in place of the years'-spread tables 216 s / 24.9 ms; the lowland core from 3 km 102 s against 176 s. The frame unchanged,
THE SETTLE TIME ~2× — then PROFILED (timers over the builders' threads, 2 M canopy texels): 674 s of thread time against 7.4 s
for the rock's placing — the 16 m run-on planes 253 s (5 837 builds of 640² cells: each material job rebuilt its tiles' planes),
the node's climate input 230 s (a `Place` built at each of 124 M reads), the cold share's misses 77 s, the cascade's 28 s. CURED
(no law changed): the run-on planes in the shared store with the held mask of the 3 × 3 tiles their halo read (a neighbour's
arrival builds one again; 64 kept, 1 MB each), each node's input kept, every quantised cache's value the law AT ITS BUCKET'S
CENTRE (one value a place whatever reads it first; the cold share in 0.25 K buckets) — 674 → 150 s of thread time, 39 builds;
THE SETTLE TIME the beech stand 132 s (control 107 s), the lowland core 106 s (control 102 s); the pictures unchanged by eye
(`pairs_g30far/cut_b297q.jpg`).
T1b–T1c (2026-11-27, the owner: "Roger that, please proceed" on the three bands — near meshes by the pack's own switches, a
density handover in the middle, the canopy term in the ground's rungs far; the terrain's rungs kept): THE TILES (each tile's
trees made once on two worker threads, batched in its own frame; the settle 350 → 165 s at the beech stand), THE CASCADES'
SLICES (127.8 → 67.6 ms GPU, the pictures the same), THE PACK'S OWN SWITCH POINTS (`lods.txt` from the four packs' prefabs;
69.4 → 60.1 ms), the try's entities RETIRED (the pass the only drawing), and A DEFECT SINCE T1a CURED: Bevy 0.20's deferred node
draws `Opaque3dDeferred` only round mesh items, so the pass's bark was never drawn (the savanna's pines stood as crowns
without trunks; their shadows stood) — the bark joins the alpha-mask phase. NOW (GPU / wall, unpaced): the savanna on foot
45.6 / 76 ms, the beech canopy 30 m 58.0 / 78 ms, the woodland 132 m with a 1 km reach 84.0 / 147 ms; ~25 ms without trees.
The sheet `pairs_g30far/t1_sheet.jpg`. NEXT: T2 (the density handover and the canopy term), §4.5's near-only foliage shadows.
T2a–T2d (2026-11-27, B298's T2): the canopy word, the crowns' bake from the packs' meshes (Blender, `crowns.txt` beside them),
the ground's canopy term past the trees and the density handover — the far forest drawn to the horizon, the trees' hard edge
at 400 m gone, 7–8 ms of GPU saved at the stands; the sheet `pairs_g30far/t2_sheet.jpg`. Open: the far field's crown pattern,
the near/far tone, the far fold's node law at the far rungs.
T2f (2026-11-27, B299): the law's own crowns past the meshes — each tile's crowns rasterised (shells, keep draw, species), a
view march through them in the ground's fragment (porous crowns, their spheres' light, the sun through them), the far forest
reading as one forest with the near meshes from 132 m; +6.5 ms GPU at the woodland. The sheet `pairs_g30far/t2f_sheet.jpg`.
B300's window: THE TREES BY DEFAULT — the trees' folder the asset library's own beside the ground's textures
(`VD_GROUND_LIBRARY`'s folder's sibling `nm/trees/glb2`; `VD_TREES` another, `VD_TREES=off` none); checked at the woodland
132 m with no `VD_TREES`: 28 variants, 132 tiles, 203 170 trees, 4 677 drawn as meshes, the crowns past them; GPU 42.6 ms.
The window: `VD_BUILD=release VD_GROUND_LIBRARY=<assets>/built30 scripts/client.sh --window`.
THE OWNER IN THE WINDOW (2026-11-27, two screenshots): three defects — (1) the far look gone (toward the sun the canopy's mean
read near-black past 1.5 km: the bake's leaves opaque, a canopy against the sun showed only its shaded sides; and the
pattern's short march showed sunlit ground the crowns nearer the eye would hide, so the two disagreed); (2) the near trees
vanished while moving (a regrouped tile's new batches waited a frame for their instance buffers, inserted by command — the
near tiles regroup every few metres); (3) the far crowns' shade weird (black, speckled by the leaves' grain, sharp, and
without its crowns at grazing views). CURED: the batches' instance buffers in the pass's shared table made in the prepare
stage (a batch drawn the frame it arrives); THE LEAVES TRANSLUCENT in the bake (PROSPECT-5's typical leaves, T/R 0.8 broad,
0.45 needle — read from memory, a named calibration owed at source; a broad canopy edge-on against a 65° sun 0.018 → 0.12
of a flat plane's light); the crowns nearer the eye than the march (the gap of the unmarched layer, Li & Strahler's, the
mean's crowns in front); the pattern's crowns lit by the bake's E shaped by their spheres (the pattern's mean the term's); the
far shade the crowns' mean transmission with a soft edge; THE CANOPY'S SKY OCCLUSION DROPPED (the meshes take none; with it
the far canopy read far darker than the same trees near). The owner also asked for the forest from orbit and the descent's
seam: the core's descent poses (orbit 400 km, 60, 15, 3, 1 km, 400, 150 m; the core's old 500 m and 200 m poses stood 2.3 km
under the ground — the datum before the fix) captured on one forest.
THE DESCENT (2026-11-27, the owner: "We should see canopies green from the orbit, and of course no circles when we are
descended"), MEASURED layer by layer over the same ground (`layer_means.py`: each layer alone — the meshes, the crowns'
pattern from the eye with `VD_TREES_REACH=1`, the canopy's mean with `VD_CROWN_PATTERN=0` too; the core stand 150 m and the
woodland 132 m). FOUND AND CURED: (1) the canopy's plants dropped above the 16 m level's top rung, and a far texel's four nodes
read only where held — from 15 km the forest beige with the held square's straight edge (`substance.rs`); (2) the mean read the
broad-leaf mix where a stand names its species — the stand's species group rides the canopy word's third byte; (3) the forest
floor under any canopy took the whole sky — its sky light now the crowns' gap at the diffuse light's mean zenith, at every
distance; (4) THE MEAN'S CROWNS WERE SHADED BY √p_s, as if each stood half down the layer (the mean 0.47–0.54 of the meshes):
now THE LAYER'S JOINT GAP (Nilson 1971, Kuusk 1991's hot spot; the view's first hit weighted by the sun's correlated path —
0.70–0.90 of the meshes); (5) the pattern's march toward the star stopped 40 m along the ground (11 m up under a 15° star) —
it now climbs past the ring's tallest top; (6) A MESH TOOK THE LAW'S HEIGHT ALONE and kept its pack's crown (a temperate beech
1.6 times the law's width): each tree now drawn at the law's crown width as well (`crown_shapes.txt`, the variant bending its
pack's shape least); (7) THE PATTERN KEPT ONE CROWN A 2 m CELL, so a ray through a porous crown met no lower one (~30 % floor
against the meshes' 5–15 %): its crowns are now their opaque equivalents, solid spheres of radius r·√k (a Boolean field of
them leaves Li & Strahler's (1−c)^{k/μ} at every view — MEASURED: the raster's cover 0.711 against the law's 0.713), the edge
on the filtered shell; (8) THE LEAVES AT THEIR LAW COLOURS (the ground split design §4's crown scan rule; `leaf_law.py`: each
foliage texture's green texels to `PLANT_LAW_COLOUR`'s broad-leaved forest or conifers, an atlas's bark kept; the dry oak's
dried leaves the law's hue at their own luminance) in a NEW LIBRARY `nm/trees/glb3` (glb2 the control), the crowns' albedo
baked again on them. NOW at the core 150 m (against the meshes): the pattern 1.00–1.17 (was 1.27–1.33), the mean 0.72–0.87
(was 0.47–0.54). OPEN: the pattern's reach still reads as a disc at 1 km (texture against the mean's flat, and the mean ~20 %
darker: in a closed canopy only the crowns' upper parts show, lit more than the bake's whole lone tree); FROM ORBIT THE LAND
NEUTRAL GREY whatever the leaves (103/104/107 sRGB; the sea 57/72/104 — the air's veil from 400 km is strong, and under it the
packs' porous crowns (k 0.69 beech, 0.20 dry oak; a real closed canopy ~0.9) show the tan litter through 17–30 % of the view,
so the forest's own colour is olive, R ≥ G).
B301 (2026-11-27, the owner's answers — the rulings file): THE CROWNS' OPACITY BY THE LEAF-AREA LAW `1 − (1 − c)^{1/c}` (the
meshes' foliage thickened by an inner copy of their own foliage, turned by the golden angle, where the law asks more than the
pack's crown holds: +10 ms GPU at the core 150 m; the pattern and the mean at the same opacity); THE HOLM OAK DRAWN BY THE
BEECHES (no owned pack holds an evergreen oak; the dry oak no longer drawn); THE CROWN IMPOSTORS (`crown_impostor.py`: each
living variant from above, its leaves at their law colours and its normals; the workers choose every tree's variant from the
folder's tables — `try_trees::variant_table`, the meshes take the same choice — and a second raster carries each cell's place
in its crown's impostor; the pattern's crowns take its colour, cover and up-facing; a hole shows the crown's inner leaves);
the light the crowns' leaves pass to the floor (PROSPECT-5's T/R times the leaf albedo, ~8 % under a beech); THE SEEN FLOOR'S
SKY the joint gap over the seen one at every layer (meshes, pattern, mean). THE OWNER: "just Color instead of canopy trees or
some believable view is not good enough" and "No, the very trees only" — THE FAR RING built (the forest design §11): far
tiles of 512 trees' cells (1 km) placed by the same law over the same points (`trees_in`), each kept as an 8 m raster of its
trees' crown cover and mean top (`try_trees::far_raster`), a 16 × 16 ring to 8 km, the canopy's mean reading the very trees'
local cover there in place of the law's smooth share. THE PLACEMENT'S COST MEASURED (`sample` on the tree workers): the points'
gathering 69 % (Matérn's thinning, the candidates' exact integer directions — 2.5 times a near tile's area for the seed shadows'
margins), the seed shadows' intensity 29 %; the bucket lists made once a bucket and the inner points' parents' intensity kept
(the trees the same in all 132 tiles, measured) cut it ~11 %; the workers half the cores. OPEN: the placement shared across
tiles (each point gathered once), the far ring's first look, the 1 km disc's texture past the pattern.
B301 continued (2026-11-27/28, "Commit and proceed" after `5f31b776`): THE PLACEMENT'S EXACT SPEED-UPS (the same trees in every
tile compared): the seed shadows' kernel constants once a point and their far centres pruned (`forest::Shadows::near`), the
candidates through a lazy three-row window — a near tile 581 → 413 ms, a far tile ~4.9 → ~3.9 s in the game (1.74 s alone,
a by-hand bench of `forest::trees_in` kept outside the repo); THE LAW'S OWN CROWNS TO 2.5 km (the ring 24 tiles a side, +5 ms GPU at 400 m and 1 km), tiles past the
meshes' reach keeping their rasters alone (~170 MB saved); every far tile within 8 km asked (the dark band near the eye cured).
The renders (`pairs_g30far/crowns25_sheet.jpg`): no flat colour and no ring at 150 m, 400 m, 1 km. OPEN: the far ring's ~4 min
fill (a fast flight), the orbit's green at a straight-down pose, the 150 m frame (~64 ms).
B301 continued (2026-11-28, "Commit and proceed" after `ac86fce0`): THE PLACEMENT'S SECOND EXACT ROUND (the same trees: five
rectangles' digests equal to HEAD's — a closed boreal far tile, a savanna near tile, a beech/holm-oak mix, a patchy mix): the seed
shadows' sums only where a point's draw falls under its chance at its 4-cell group's CEILING (`forest::Shadows::ceilings`: each
shadow's kernel at its distance to the group's centre less the group's radius, a step table over it, 10⁻⁹ and a millimetre for the
rounding), the trees beneath read before the canopy's sum, Matérn's rule reading its neighbours lent in place
(`points::CandidateSource`, `Level::kept_from`; `kept_with` the same rule through it), a cell's area and stands once, the lattice
corners shared by four cells (`Level::corner`, `candidates_at_corners`) — the bench 1.22–1.85× (a boreal far tile 1.61 → 0.87 s);
IN THE GAME at the core 1 km: near tiles 370 → 253 ms, far tiles 3.1 → 2.7 s, the rings filled in 139 s against 183 s. THE FAR
RING'S LEVELS (`try_trees::FAR_MIPS`: the cover's mean, the top by cover; the shader the two levels round the footprint) AND ITS
FADE into the law's share at 6–7.5 km from the eye's ground point (MEASURED from 15 km straight down: the ring stood as a 16 km
speckled square of tile steps; now a faint disc). THE ORBIT STRAIGHT DOWN (`nadir_poses.py`, accounts 1655–1657): the land grey at
400, 60 and 15 km (95/99/106 sRGB at 400 km; the canopy term off 117/109/112) — the crowns' bake from above R/G 0.86 against the
leaves' 0.78 (the bake's light white, bark in the mean), the litter between, the air's veil and the tone curve. DECOMPOSED BY
RENDERS (`pairs_nadir/orbit_decomp.jpg`; `VD_SKY=0` the air off, `VD_TONEMAP` a bench's control): THE FOREST'S OWN COLOUR IS
OLIVE-KHAKI before any air (15 km 100/99/75, 400 km 93/93/79 sRGB: linear R/G 1.0 — the sunlit litter in the law's 16 % of gaps,
three times the crowns' brightness under a 68° star, and the crowns' bake at 0.86), the air turns it blue-grey (R/G 0.93, B/G
1.07), the tone curves change nothing (AgX 117/120/122, none 103/107/111). Earth's forests read R/G ~0.5–0.6 from orbit. ALSO
SEEN from 400 km: the far fold's node-sized pink blocks with straight edges (T2a's registered rung consistency, a B233 defect).
THE OWNER: "Cure by law first"; on the disc: "a believable view but yet performant … no seams … not Earth specific" — THE DISC
CURED by the pixel (the clumps' texture faded while the pixel's short side goes from one far texel to three; the radial fade at
7–8 km): no disc at normal contrast from 15 km, the grazing views at 150 m and 1 km keep their texture. THE COLOUR SPLIT (the
floor alone with the air off, R/G 1.33): the forest's own colour is the sunlit litter at 0.23 of its brightness (44 % of the
red, 33 % of the green — the law's 16 % of gaps at this stand's canopy share 0.84, a warm-temperate beech and holm oak forest)
and the crowns at R/G 0.86. THE TARGET CORRECTED (a read-only study of the sources, `scratchpad/tools/p5.py`): Earth's forests'
0.5–0.6 is MODIS's narrow bands; in Rec.709 a closed forest reads ~0.75 ± 0.05 (Zhang et al. 2006's Bartlett forest, modelled);
per-band leaf transmittance (PROSPECT-5, Feret et al. 2008: red T/R 0.6–0.9, blue ~0) and the recollision law (Smolander &
Stenberg 2005, `p = 0.88[1 − e^(−0.7·LAI^0.75)]`) lower the crowns' R/G only to ~0.71–0.75; the leaf colours themselves read
redder than PROSPECT's (broad 0.78 against 0.64–0.68; the conifers 0.87 against measured Norway spruce needles' 0.71 — the mean
holds glaucous blue spruce). OPEN: the crowns' bake with per-band transmittance and many bounces (the multiple scattering by the
renderer's own physics), the leaf spectra's source; the node blocks.
B302 item 3 BUILT (2026-11-28, "Adopt measured leaves"): the broad leaf (0.0752, 0.1101, 0.0371) by PROSPECT-5 at ANGERS' mean, the
conifers (0.0956, 0.1347, 0.0582) by 344 measured spruce needles, their transmittance by band (`vd_client::substance::
LEAF_TRANSMITTANCE`; the crowns' light in the shader by band; `ground_law_colours.md` B302); a NEW TREES LIBRARY `nm/trees/glb4`
(the window's default now; glb3 the law leaves before): the leaves (`leaf_law4.py`), the crowns' bake with a translucent closure
by band (`crown_tau4.py`, `crown_fold4.py`; its opaque shares kept from glb3 — the bake's hulls caught stray pixels), the
impostors; a NEW GROUND LIBRARY `built31` (built30 with the four plant layers at the new targets). The crowns from above: R/G
broad 0.864 → 0.787, needle 0.874 → 0.744, fir 0.854 → 0.714, pine 0.857 → 0.720. PAIRS at one hour (`pairs_nadir/
leaves_pairs.jpg`, linear R/G at the centre): 150 m 0.86 → 0.79, 400 m 0.87 → 0.81, 1 km 0.87 → 0.82, 15 km 0.92 → 0.89, 15 km
without the air 1.02 → 0.97, 400 km 0.91 → 0.88 — greener near, little from orbit: THE FLOOR STILL CARRIES THE RED (the law's 16 %
of gaps seen sunlit). NEXT BY LAW: the seen floor's sunlit share by the crowns' height over the floor (Li & Strahler's mutual
shadowing — a crown 15–20 m up throws its shadow h·tan θs aside, so under a 30° sun most seen gaps lie in shade; the term's hot
spot reads the crowns as reaching the ground). ALSO SEEN: pink straight-edged blocks on the far rungs from 400 km with the canopy
term off too — a ground-material defect of the far fold, registered.
B302 next by law (2026-11-28, "Go"): THE FLOOR UNDER THE TRUNKS — the canopy term's floor joint gap through the trunks' free
height (Kuusk's shared path from `b = top/crown − 1` crown depths under the crowns, `layer_floor`; the stand's trunk space rides
the canopy word's fourth byte, `vd_client::ecotone::trunk_space`); typical stands 18.4 m / 9.9 m → b ≈ 0.86 (the census).
MEASURED BY PROBES (the check paint, temporary probes since removed): the byte reached the term and the term's direct share fell
(the seen floor's sky 72 against 99), yet THE PICTURE DID NOT MOVE — FOUND: THE LIGHT PASS APPLIED THE SURFACE'S OWN SUNLIT SHARE
(`directional_shadow_factor`) ONLY INSIDE ITS SHADOW-MAP BRANCH, and the sun's maps are off once the eye is past the shadows'
reach (15 km, orbit): from high up the far forest drew fully sunlit whatever its law said, and the term's light popped in at the
shadows' reach. CURED (`vendor/bevy_pbr`, PATCH.md: the factor applies whether or not the maps are on; one for every other
surface) together with THE TERM'S COLOUR BY ITS PARTS' LIGHT (`as_gbuffer`: the pixel's colour its parts' under the star at the
mixture's luminance — a floor in shade adds little of its litter). PAIRS at one hour (`pairs_nadir/lightpass_pairs.jpg`): 150 m,
400 m, 1 km UNCHANGED (the maps on there); 15 km 99/104/105 → 67/80/98 (R/G 0.89 → 0.70), its own colour without the air 0.120/
0.124/0.061 → 0.044/0.046/0.022 linear (R/G 0.97 → 0.95), 400 km 88/94/100 → 66/76/95 (R/G 0.87 → 0.74) — the far forest ~2.7×
darker (its effective green reflectance ~0.07, Earth's canopies' reading), so from high up the air's blue rules it; its own hue
still olive (the sunlit litter three times the crowns' brightness carries ~a quarter of its direct light; the beech crowns' bark).
FOUND ON THE WAY: (1) a STRAIGHT EDGE while the far ring fills — the very trees' cover (~0.80, clumped crowns overlap) under the
law's share (0.84, crowns at random) shows now the light counts: the two must agree in mean (a law for the clumped cover);
(2) THE PINK 8 km BLOCKS are places where the canopy word is nought in node squares (the check paint), a canopy-word defect.
B303 (2026-11-28, "Keep it, cure seams next"): THE SEAMS THE LIGHT SHOWED, measured by probes (the check paint; a probe of the
material words, since removed). (1) THE STRAIGHT EDGE FROM 15 km WAS THE TERM'S NADIR LINE, not the ring's fill: the seen crowns'
lean toward the eye's side took the side's UNIT vector, which flips across the nadir — now the side's length is the view's sine
(the lean's mean nought straight down); the line gone, the hot spot's smooth gradient across the view stays (the canopy's own).
(2) THE TERM'S FOLD OF THE VERY TREES (`try_trees::far_fold`): the held far tiles' mean cover over the law's mean share on their
points (the law's share rides each far raster's blue byte) multiplies the law's share wherever no far texel is held — a tile
landing changes only the texture, the ring's edge and the near crowns agree in mean. (3) A WATER NODE'S LAND: a lake or sea node's
row refused every plant though the finer levels draw most of it as land — its land neighbours' mean rain and demand now
(`ecotone::Field::node_in`), and no plant on the water the fine books hold (each place's DRY SHARE from the wet marks,
`dry_share`). (4) THE PLANTS ON THE FAR COPIES: where no finest level is held the plants read the books' finest held coarser
level (`coarse_height`, `FineBook::sample_at`; the book's level read now bounded — an unheld level answers none). (5) THE PINK
8 km BLOCKS MEASURED: lawful bare ground — dry high plateaus at 3.1–3.6 km (rain 750–1 250 mm, demand 1.3–1.7 × rain), the
plants' law grows nothing there — their staircase outline the 8 km world's level plateau (its margin on the node grid), kept by
the solved ground at that scale: a terrain shape's matter (the macro world's plateau margins), not the forest's, registered.
PAIRS (`pairs_nadir/seams_pairs.jpg`): the near views unchanged; 15 km R/G 0.70 → 0.71, 400 km 0.735 → 0.718.


B304 (2026-11-28, "Commit, then forest wind"): T3 THE WIND IN THE TREES BUILT (client only, look only: no new data, no wire,
SL10 untouched). THE LAWS, read at source by a read-only study (its tags kept: some through a quotation, marked in the code):
each tree's first bending mode `f = 0.0766 + 3.1219·DBH/H²` Hz (Moore & Maguire 2004, eight conifers; pines `0.0948 +
2.6552·DBH/H²`; checked by a cantilever's `≈ 417·d/H²` and Jonsson et al. 2007; broad-leaved trees the same until Jackson et
al. 2021's `f ∝ H^−½` is read), its shape `(z/H)^1.5` (the cantilever's, within 0.03), its crown top's mean lean `½ρC_dAU²·
a²(3H − a)/(6EI)` × a paraboloid stem's taper 1.7 (C_d 0.5, green wood 8 GPa, the crown's drag at its centre) with the crown's
streamlining `(U/U₀)^−0.72` (Mayhead 1973), the canopy's gusts by Davenport's response (a slow lean following the eddies at
`U_c/Λx` ≈ 0.15 Hz and the mode's ring, each of RMS `(2 + V)·I_u` of the mean, `I_u` 0.55 at the canopy top), the branches
`∝ U^(11/6)` (Tadrist et al. 2018) tuned near the stem's own frequency (×1.3; Spatz et al. 2007's multiple resonance, a Douglas
fir); the wind at the crowns' tops the
climate record's (the season's, B156) taken from 10 m through a blending height to the canopy by Raupach 1994's profile
(~0.48 × U₁₀ over a 20 m forest); the air's density `p/(g·H)` from the charter. ONE RULE FOR EVERY TREE: the packs write their
wind weights each in their own convention (the firs' bark nought, the pines' foliage in blue, the beeches' bark red rising with
height, the dwarf pine white), so no pack's weights are read — a branch bends as a cantilever from the stem `(3ξ² − ξ³)/2`
(ξ its distance from the stem's axis over the crown's radius), one phase a branch from its azimuth and height (smooth). THE
OWNER ON THE FIRST CLIPS: "The motion of the whole tree is ok, but leaves are too fast and bad" — the foliage cards had a single
leaf's 6–8 Hz flutter (a card is a twig's cluster: the whole card shook, its corners on separate phases) and the branches a phase
hashed by 1.5 m cells at ~1 Hz (cards tore at a cell's edge): now THE CARDS MOVE WITH THEIR BRANCH and a leaf's own flutter waits
for foliage with a pivot per leaf. The clock: two wrapped clocks
faded into each other (an `f32` of hours would step the flutter, a plain wrap jerk every tree). THE STANDS: the sunlit forest
edge at 73° S (the far south's polar day; agent 590 and new keys 1591 at 25 m, 1592 at 2 m). MEASURED (each pixel's spread over
a recording): the crowns' wind held at 6 m/s 5.3 levels at 25 m and 5.9 at 2 m against 0.28 and 0.10 in still air (the
reconstruction's own shimmer); the floor's sunflecks move with the crowns. THE LAW'S OWN WIND at the stand 1.54 m/s at the
crowns' tops (the home planet calm, B148): the trees nearly still (0.57 levels). THE COST (unpaced, the GPU's passes): +1.0 ms
at 2 m (94.8 → 95.8 ms) and +3.5 ms at 25 m (102.2 → 105.6 ms) — the near forest's own frame (the prepass ~90 ms: the trees'
depth and cascades) the registered cost, not the sway's. `VD_TREE_WIND_MS` (the crowns' wind held) and `VD_TREE_TIME_RATE`
(the clock slowed for a recording) bench holds only. THE LOOK GIVEN on the cards-with-their-branch clips (B305: "Good, commit"); committed; NEXT T4.

B305 continued (2026-11-28): T4 BEGUN WITH THE TROPICAL FOREST (the census's 17 % of the forested land drawn as nothing).
THE LAW (`forest_sources.md` §10, read at source): LPJ-GUESS `global.ins`' TrBE as `Species::TropicalEvergreen` and TrIBE as
`Species::TropicalPioneer` — the coldest season ≥ 15.5 °C their one gate, the tolerant and (new) intolerant shade groups, 500
and 200 years; Jucker's tropical row (Indo-Malaya, a named calibration); Bullock's vertebrate seed shadow (40.01 m); TrBR a
NAMED GAP; `europe.ins`' allometry kept (nearer Feldpausch 2012's tropical stems than `global.ins`'). The home planet's census:
TrBE leads 8.5 % of the stands, TrIBE none (the canopies closed: cover median 0.8 — the pioneers' 2.5 MJ floor gate shuts them
out, as LPJ-GUESS's shade groups say). THE PACK (the owner's SeedMesh "Jungle – Tropical Vegetation", the Unity Asset Store
EULA, outside git): thirteen broad-leaved trees (five jungle trees with their climbing Monstera, two tall, four medium, two
small) converted at the pack's Unity import scale (`seedmesh_inventory.py`: each FBX's slots to its Unity materials by its
.meta; `seedmesh_materials.py`; `seedmesh_convert.py` joining each level's tree and climbers); the palms wait for a law; the
leaves to the measured broad-leaf law colour (`leaf_law5.py`: linear 0.174/0.260/0.013 → 0.076/0.111/0.037); the crowns'
bake and impostors on the converted geometry (`crown_tau5.py`, `crown_impostor5.py`); LIBRARY `nm/trees/glb5` = glb4 + these.
TWO FINDINGS on the way: (1) THE BENCH AND THE GAME READ A NODE'S AIR TWO WAYS — the bench the solved row's temperature, the
game the record's sea-level air less the lapse (0.4–0.7 K colder at the tested tropical coasts) — at a gate (15.5 °C) the two
disagree: registered. (2) THE TREES STOOD ONLY OVER THE SEA'S DATUM — a dry tropical coast plain 4 m under it (no water drawn)
stood treeless: the trees now stand on the dry share of the finest water held, as the plants do (`ecotone::dry_at`), the datum
only where no water word is held. (3) THE BARK'S BASE COLOUR FROM ITS OWN FAMILY: the SeedMesh materials' base-colour slot names
a file the pack lacks, and `_MainTex` was a stale orange — the base is now the "basecolor" sibling of the material's own normal
map (the jungle trunks grey-brown; the tall and medium trees keep the orange their material names). THE LOOK (`shots/
trop4_pair.png`, `north_sheet.png`): the stand 3° N from 120 m and 45 m at 1.5–4.5 km — the jungle trees over an open woodland
(the near tiles' law canopy share 7–9 %), the far crowns faint and their shadows dark (B298/B299's near/far tone). The levels
table's rows from the pack's own LOD groups (`seedmesh_lods.py`). B306: committed; NEXT the far crowns' tone, then T4's rest.

B307–B308 (2026-11-28): THE TROPICS' DENSITY ("Isn't the tropical forest way more concentrated?"). MEASURED (`VD_DEBUG_CANOPY`, the
canopy law's parts at the plain): rain 527 mm a year against a demand of 901 mm — Walter's topsoil takes it all, the trees' deep
root zone dry, their share 5–17 %; the wettest tropical stands in the sun's window −336 mm (6–7 % canopy) — A SAVANNA BY THE
CLIMATE'S OWN LAW (B307, accepted). THE STEMS BENEATH (B308): the tropical zone's steady curve the savanna woodlands' demography
(`forest::Zone::demography`, `forest_sources.md` §11): k 0.118/cm (Fraver's boreal 0.054); a dry tropical stand at 70 % cover 190
stems/ha ≥ 10 cm, 8.8 m²/ha (miombo 204, 8.7); the renders (`shots/stems_pairs.png`) 1 943 → 2 812 and 4 427 → 6 136 trees.
Named gaps: the wet forest's Weibull, the pioneers' gap recruitment, a tropical snag time. Committed; NEXT the far crowns' tone.

B309 (2026-11-29): THE FAR TREES. (1) THE FAR SHADOWS (`ladder_fade.wesl::crown_sun`): stamped copies at a low star — the march from
the ground in 4 m steps (longer than a savanna's 1.5–2 m opaque crowns), the crowns' heights filtered against the empty cells'
zeros (an edge cell's column at half height; now premultiplied by cover in `try_trees::crown_raster` and divided back), sampling
stepping over small crowns (a quarter-cell march cured it at +8.5 ms): now the crown layer alone (`jac_v.w` the ring's lowest base),
walked cell by cell (an empty cell one read, a crowned cell sampled by the ray's crossing), each crown shading once (its cells'
word); closed forest ±0, savanna ~+5–7 ms. (2) THE OWNER ("no trunk … no leaves … works only when the forest is very dense" → "Real
trees farther only"): the trees whose crowns stand alone in the Boolean field (`try_trees::isolated_share`, `(1 − c)⁴`) drawn as
themselves to `PATTERN_REACH_M` (faded with the pattern), never written into the pattern; trees under 3 px the canopy term's; far
trees one batch a tile (33 442 → 6 204 batches); a lean tile keeps only its standing-alone trees (1.96 M → 192 k held at the conifer
edge). MEASURED (unpaced, this M4): the savanna view GPU ~40 → 59 ms (21 884 trees drawn), the conifer edge ~110–117 ms as before.
REGISTERED: the far crowns' bodies still draw as the raster's columns (slabs) when the pattern draws near; the canopy term's mean
still counts the standing-alone trees' cover past the near band (≤ ~5–7 % darkening on open stands); the standing-alone trees cast
shadows only within the cascades' reach. Committed; NEXT T4's rest.

B310–B313 (2026-11-29): STEP 3's GRASS. T4's rest registered (B310: snow on crowns → WP5, the dwarf pines' shrub layer, the
saplings' law, a dead beech asset). THE DESIGN `docs/investigation/2026-11-29/grass_by_law_design.md` (revision 2 after
`grass_by_law_review.md`'s 7 blocking findings; sources `grass_sources.md`, incl. §7 the understorey's light-compensation law) and
the study of `bevy_grass` 0.20.6 (its own Bézier blades only, no mesh clumps, no alpha test). THE OWNER: the machinery by
usefulness, the kinds blended, no strict line, the cards drawn, the wind ALFALFA, herbs under trees after the light law, the savanna
grass's purchase too expensive — the owned packs first (B311); clumps to 12 px (B312); translucent blades and a bake in our own
engine (B313). BUILT (bench, `VD_GRASS=<library>`; library `voxeldust-assets/nm/grass/glb2`: 48 Meadow/Mountain variants, the
blades at B302's measured leaf colour, each variant's one-sided leaf area and nadir cover baked from its mesh and cut-out):
`client_render::try_grass` — the open ground's law per point (`ecotone::Field::open_at`), Poisson clumps placing the leaf area
`L = −2 ln(1 − g)` (Cai's own k), JULES's height `0.5·L^(2/3)`, each clump's keep and level tested ON THE GPU every frame against
one curve (`tree_pass.wesl` `grass_drawn`, the rank and level dither per instance; batched once per 32 m tile, cut per clump by rank
with a 6 m margin), shadows into the nearest cascade only; THE GROUND'S SIXTH MATERIAL WORD (`substance::pack`: the grass's share
of the cover and the open green, client-built) and THE FOLD (`ladder_fade.wesl` `grass_fold` and THE GRASS TERM: the sward the
clumps leave, `g_t = 1 − (1 − g)^(1 − k)`, drawn by the bake's seen blades and soil by view and sun, the canopy term's pattern);
the blades' light through them (`tree_pass.wesl`, `GRASS_LEAF_TRANSMITTANCE`, the passed light written by the canopy term's
G-buffer trick). MEASURED (savanna stand, walker's eye, this M4; no grass 47.6 ms GPU): clumps to 3 px +53 ms (2.95 M clumps),
6 px +31 ms, 12 px +14 ms; the hard line cured; the translucent blades a lively yellow-green under a low sun. OPEN: the far grass's
tone against the clumps (the bake now by the engine's own shading rules, `grass_bake.py`), the season colours, the honami,
hashed alpha and B27's gate, the tundra shrubs.
B314 (2026-11-29): THE FAR GRASS MEASURED IN THE GAME — the term's table carries the drawn ratio of the clumps to the term
(`grass_fold.txt`, `measure_fold.py`: nine savanna poses with the clumps and with the term alone, the star 23–24° up; sun behind
1.4–2.0, facing 0.3–0.5); the far rungs fold their sward by its own share (no open green in the far shares: a NAMED INTERIM); the
sward matte over its seen blades. The far grass within a few levels of the clumps at every view (walker, 20 m, facing the sun); GPU
+16 ms at the walker's view. REGISTERED: the fold at one stand and one sun height (held at every height); the sky's light through
the blades; the blue of the transmitted sun in the term; the far shares' open green. NEXT (B314's "Commit, then season colours"):
the green/straw season by law, the honami, the flicker gate (hashed alpha).
B315 (2026-11-29): THE GRASS'S SEASONS — `ecotone::grass_green_seasons` (LPJ-GUESS 3.0's grass phenology [S]: GDD5 ramp 100 since the
last cold season, the raingreen water scalar 0.35 on the topsoil bucket, emax 5 mm/d) at each place's own air (`Field::grass_seasons`,
cached by node and 0.25 K), its bits in the sixth word's last bytes and on each clump (`stretch.y`'s whole part); the season read off
the drawn sky into the crowns' table (`far_off.w`) and the trees' pass uniform (`clock_w.zw`); the straw by the measured dry grass
over the lawn (3.81 / 1.91 / 2.44, `straw_fold.py`). REGISTERED: the far fold's shares carry no seasons (green all year there, a NAMED
INTERIM); the straw's own transmittance (the leaf's kept); the green texel share of the far blades a library mean (0.525).
B316 (2026-11-29): THE HONAMI — `try_grass::Gust` (the drift ∫ 1.4·U_h along the wind under the eye, f64; two bands round λ/3.24,
the noise's measured peak; each tile's place modulo 2¹⁶ cells), `tree_pass.wesl`'s `honami` (value noise with its exact gradient,
the last frame's field by the gradient for the motion) and `grass_tilt` (the blades' normals by the bend); `grass_wind` by FAO-56;
f₀ alfalfa's 1.05 Hz. +3.6 ms GPU at the savanna walker. REGISTERED: each client's own drift; the body's lattice axes; the linear
gust factor (as the trees').
B317 (2026-11-29): THE GRASS'S FLICKER GATE RUN (B27) — still stand, wind nought, 142 frames: today's cut 99.30 / 99.71 % within one /
two levels (walker), 99.62 / 99.88 % (20 m); hashed alpha 98.98 / 99.58 %; turned 95.28 / 96.78 %; no grass shadows 99.33 / 99.72 %;
one mip coarser 99.57 / 99.82 % (softer). TODAY'S KEPT; REGISTERED: the isolated specks (the reconstruction's own on cut-out foliage;
the trees' crowns 99.53 / 99.84 %); the trees' pass reads its textures at the plain mip (the reconstruction's −1.58 bias not applied
there — a reading, not changed). `examples/still_eye.rs` (the eye's rule at a still stand, the identity mapping).
B318 (2026-11-30): THE FOLD AT A SECOND SUN — the 10–13° savanna stand (node 5233974, lat 3.3°, lon −112.0°; poses 1762–1770): the
clumps over the term with the 24° table 0.91–1.06 (behind straight down 0.91; the rest within ±6 %) — the table holds; REGISTERED: the
high sun (36–40°) unmeasured (the old world file's stand is sea now; the current world read with the cluster down). NEXT G3: the
tundra and alpine shrubs, the dwarf pines at the treeline.
B319–B322 (2026-11-30): THE SHRUBS ABOVE THE TREELINE (`docs/investigation/2026-11-30/shrubs_by_law_design.md`, `shrub_sources.md`):
`vd_terrain::substance::shrub` (BIOME4's tundra rule and GDD0 forms, CAVM's heights by the SWI, the snowpack by the seasons, the snow
bound where a season freezes at Scott's 27 %, the páramo's zonation where none freezes — `shrubs_of`), `vd_terrain::forest`
(`Species::DwarfPine`/`Willow`, `Zone::Shrub`, `shrub_stand`, the 1 m shrub point level), the client's ecotone (the woody share past
the years a tree stands; each node's alpine belt; each point's share, height and kind — willows where the place's water passes its
demand), the trees' tiles' shrub pass (near tiles in reach only), THE SHRUBS' OWN BAND (meshes to their 3 px; the ground's term in
the shrub crown kind; no raster), glb6 the trees' library. The home planet's 4 800 m plateau: páramo willows 0.67–0.73 m; on foot
37.5 ms. NEXT: the shrubs' fold; their patchiness. REGISTERED: the small shrubs' meshes (the owner's Megascans download); the
páramo cover the canopy law's; no shrub placing pattern at source.
B323 (2026-11-30): THE SHRUBS' FOLD — measured on the plateau (nine poses, meshes against `VD_SHRUB_TERM_ONLY=1`): 1.93–2.41 from above,
0.46–0.99 at grazing views; `glb6/shrub_fold.txt` into the crowns' table's tail, multiplying the shrub term. NEXT: the herbs under the
trees (the light law's constant first).

B324–B325 (2026-11-30): THE HERBS UNDER THE TREES — `vd_terrain::substance::ecotone::{herb_floor, lpj_floor_light, grass_of_herbs}`
(the floor's herbs by the light the woody layer passes; LPJ-GUESS's 4.6 mol a day weighted by the seasons' light; the grass to
Ellenberg L6's 20 %, the ferns the rest), the client's ecotone (each point's herbs and grass under its trees' or shrubs' green; the
texel's floor the herbs whole, the litter `c·(1 − h)`), the grass pass's shade guild (`fern` rows; `nm/grass/glb4`). LPJ-GUESS's the
default (`VD_HERB_LIGHT=off|cai`). On foot at the edge 30–36 % light: herbs 0.68–0.74 of the floor. REGISTERED: the ferns' heights,
water and far term; the grass clumps still a bench switch (`VD_GRASS`).
B326 (2026-11-30): THE GRASS AND THE FERNS DRAWN BY DEFAULT (`nm/grass/glb4` beside the ground library; `VD_GRASS=off`); the herbs'
cost at the conifer edge +11.4 ms GPU (126.3 against 114.9 ms). NEXT: Step 3's rocks by law (sources first).
2026-11-30 (the owner: "Is it me or the grass growing in rows?"): THE ROWS WERE THE SHRUBS — placed on the trees' Matérn points (one a
metre, kept apart), which the shrubs at their law's density took nearly whole, so the near-regular set read as rows from a slant (and
held the cover under the law's); ruled out the grass meshes, the ground's scans, the relief, the levels and the canopy term by renders.
CURED: `forest::shrubs_in` keeps each cell's four candidates on their own draws at the stand's chance (a Poisson field: no placing law for
shrubs was found, B319); the shrubs' level its own byte (0x83, it shared the parents' 0x82).
B327–B328 (2026-11-30): THE ROCKS WHERE ROCK IS (`vd_client::rocks`, `try_rocks`; sources `rock_sources.md`, `rock_breakdown_sources.md`;
design `rocks_by_law_design.md`): Verdian's clasts per kind (each kind's province's bare rock), the soil law's bare cells as their joint
blocks, the talus traced below the steep rock by Jaboyedoff's energy line, the surface's top layer; the Mountain pack's 30 rocks;
THE DEFAULT (`VD_ROCKS=off`). +19–28 ms on foot. NEXT: the law colours, the channels' boulders. REGISTERED: the supply–breakdown form
(the coarse share's law), the far band past 300 m, the soil mantle's clasts.
B329 (2026-12-01): THE ROWS' REAL CAUSE — every object stood on `drawn_field_m`'s per-cell staircase (one height a 1.2 m cell; ~1 m a
cell on a 42° slope), so from a slant each row of cells gathered its objects into a band; NOW `vd_client::chunks::drawn_between_m`
(the four cells blended as the mesh draws them) for the trees, shrubs, grass and rocks. The rocks at their kinds' law colours (the
instance tint, `rocks.txt`'s texture means). NEXT: the channels' boulders (Lamb et al. 2008).
B330 (2026-12-01): THE CHANNELS' BOULDERS (`vd_client::rocks::competence_m`: Lamb et al. 2008 on Leopold & Maddock's depth at each cell's
mean discharge; past 22° colluvial) — each cell's channel share draws its clasts past its competence. At the gully: 96–98 % of channel
cells colluvial. STEP 3 CLOSES (registered: the small shrubs' meshes, the flowers, the rocks' far band, the supply–breakdown form, the
channel's place in its cell). NEXT: STEP 4 — the water's own volume.
B331–B333 (2026-12-01): STEP 4's WATER. B331's slice plan (`docs/investigation/2026-12-01/water_volume_slices.md`) CORRECTED the
same day: V1 (the top) and V2 (the waves' height, S5) were already built and on (B158). V3 BUILT — the floor under the water (rung 0's
columns over water ask the ground within the water's visibility, `digest::surface_column_top_floor`; a rung-0 piece with water
builds its floor companion, `ChunkGeometry::floor`, drawn as the piece's child), the medium for an eye under the surface (the
vendored sky pass, `AtmosphereSettings::water_depth_m` from the eye's depth in f64, `water_view`; `VD_UNDER_WATER=0` off), the
surface from below (Snell's window from the environment map, the sun by Walter et al. 2007, the deep water's light past the critical
angle, `ladder_fade.wesl`'s `water_from_below`). Renders at a sea 27 m deep (`sc0`): the grey ceiling and pale air gone, Snell's
window right, but a dark navy under pure water. B332: THE SEA'S CASE 1 WATER (`vd_client::ocean_optics`: Bricaud, Loisel & Morel,
Morel et al. 2002, Fournier–Forand at the backscatter fraction, δ-Eddington; chlorophyll 0.2 mg m⁻³, Dierssen 2010, a named Earth
calibration) in both shaders — visibility 26–32 m, blue-green under the surface, a darker slate blue from above. B333: Case 1 kept;
NEXT the eye's adaptation (the camera's exposure by a published law) and the sea floor's sediment by law (both researched first).
B334–B335 (2026-12-01): THE EYE'S ADAPTATION BUILT AND ON BY DEFAULT (`vd_client::eye_adaptation`: the whole view's log-average
luminance drawn at `d₀·C∞(L_da)/C∞(L_a)` on Crumey's eye law, the camera meter's d₀, Durand & Dorsey's time; the meter pass
`eye_meter.wesl`, Bevy's gpu_readback, the camera's pre-exposure, the histories carried across each step; `VD_EYE_ADAPT=0` off).
Under the water clear blue; daylight within ±0.5 stop. NEXT: the sea floor's sediment (George & Hill's mud line at the average
significant wave height; the measured colours; the slice plan §9).
B335 (2026-12-01): THE SEA FLOOR'S SEDIMENT BUILT (`vd_client::sea_floor`; the slice plan §10): George & Hill's mud line at the
seasons' average waves, carbonate by the 18 °C winter and the photic zone, rock past repose; from above the water vertex's word
(the floor's albedo), from below the kinds `SeaSand`/`SeaMud`/`SeaCarbonate` (library `built32`). TWO DEFECTS FOUND IN ITS FIRST
RENDERS, CURED: (1) an all-water texel wrote the weathered face into the province rocks' array (index past its end) — every such
texel's worker panicked and 2 577 near pieces never built, so the near sea drew a coarse rung's water (smooth waves, no glint); now
today's words with the sea's cover; (2) the sediment bytes written before the sheet's thinning read as a river's share in its deep
test — now written after it. AND THE COST: the Case 1 water's phase quadrature, the photic depth and the water's visibility are
worked out once (they were recomputed per piece and per column), and the floor's law reads the climate's cells once for all the
seasons.
B336 (2026-12-01): THE SEA FLOOR KEPT; the window's library `built32` (`VD_BUILD=release VD_GROUND_LIBRARY=<assets>/built32
scripts/client.sh --window`). NEXT: V4, the narrower rivers.
B336 (2026-12-01, after the commit `aad8fe25`): A DEFECT IN IT FOUND AND CURED — the three sea floor kinds made 35 kinds, nine `vec4`s,
while both ground shaders still stated eight (`MATERIAL_KIND_VEC4S`, held equal by `detail.rs`'s test, which was not run): every word
after the kinds in the ground's uniform (haze, variants, crowns, grass) was read shifted — on land an orange ground and darkened snow
(the gully from 25 m, MEASURED: 77 % of pixels past 8 levels). Now nine in both; the gully matches the build before the sea floor.
And the sheet's deep test now reads the sea floor's law itself (the shader's floor under the water), its thresholds measured anew
for the Case 1 water: sand ~64 m, mud ~40 m, rock ~74 m, carbonate ~93 m.
V4 (2026-12-01, B336's next step): THE NARROWER RIVERS BUILT (the slice plan §11; DEFERRED D-TERRAIN-24) — a river narrower than
the 16 m cell draws its share as water by the sea's laws: its mean depth by Leopold & Maddock at the width its share states
(`vd_client::narrow_river`, the eye's row), its bed (the ground's paint) seen through it (`river_paint`), and THE WATER'S COAT (the
vendored deferred G-buffer's first clearcoat: the coat's level normal and strength in the emissive word, its Cox & Munk roughness at
the eye's wind in the metallic byte; water's normal reflectance 0.0204 for every coat). FOUND ON THE WAY, BEFORE V4 AND CURED: the
client ABORTED ("IO Task Pool (2) has overflowed its stack") on views that first ask for many plant and rock models (a savanna from
270 m, the ridge over the gully from 1.2 km; 3 of 3 runs of the build before V4 at one stand): the engine's glTF loader waits inside a
task scope and its IO thread runs the next queued load inline, one nested loader per queued model (the crash report's frames); the
client now makes the IO pool itself with 64 MiB stacks (`try_assets::io_pool`, the engine's thread rule) — the same views load whole
on the first try. `examples/water_probe.rs` fed a tile's levels in directory order (finer records refused, every tile "not held") —
now coarsest first, and `VD_PROBE_RIVERS=n` lists the strongest narrower rivers' cells.
B337 (2026-12-01): V4 KEPT AS THE FAR FORM (the renders: `v4_sheet`, the savanna's river) and committed with the IO stack cure; NEXT
PROPER RIVERS — a design with reviews (the network to the client, the river's surface and current by law, R.A.M 3's textures).
B337's design (2026-12-01, documents only): `docs/investigation/2026-12-01/rivers_design.md` (revision 1) and its sources
(`rivers_sources.md`). MEASURED for its SL6 ask (`examples/river_list.rs`, the game's 16 m solve, four tiles): every carve channel
down to the 0.22 m head 5–8 KB a tile (1.3–1.8 % of the tile's record), ≥ 1 m 1.4–4.2 KB. FOUND: the hydraulic geometry's own
current is slope-blind (`U = 0.64·Q^0.1`) — Ferguson's resistance law is the lawful closure (the owner's question Q2). Two reviews
running; then the owner's six questions.
B338 (2026-12-01): THE RIVERS' DESIGN REVISION 2 RULED — R0's bench of every hydraulic law first (renders at a savanna, a plain, a
mountain and a gully), then both fine levels move once with the river list (SL6 yes, size from R0); the channel kernel on both hosts,
streams under 2 m drawn with their depth near the eye; our ripples, R.A.M's foam only. NEXT: R0 — the sources read at source, the
runoff discharge first.
B339–B340 (2026-12-01/02): R0 BENCHING — the runoff discharge (`fine::carve::RIVERS_RUNOFF`, a bench switch; off byte for byte), the
formative discharge from the seasons (B221's bucket on the climate record; wettest/mean 7.5 savanna, 2 mountains), the game's width
coefficients found unsourced (Leopold & Maddock state none), Li 2015 refuted, PARKER 2007 RULED (sand relations by bed). NEXT: the
grain law, the stage and current, gradually varied flow, perennial water.
R0 (2026-12-02): the rivers' laws benched as one chain (`fine::hydraulics`, `examples/river_list.rs`; the design §11–§12): sand-bed
savanna creeks 0.16–2.2 m wide at 0.13–0.29 m/s, flowing in the wet seasons; silt-bed plain channels; gravel mountain streams 0.2–0.6
m/s, perennial. In-game pictures need the build.
B341–B342 (2026-12-02): THE BUILD BEGUN (the design §13.1–§13.2) — the game's 16 m entry by law (`fine::l2::solve_l2_rivers`) behind the
shard's `VD_BENCH_RIVERS=runoff|law` (the 16 m word salted), the 128 m level by law on the bench (`fine::l1::solve_l1_rivers`); the
slope measured over the reach (a 10⁻⁵ floor removed), no channel under standing water, each mouth's water from its control; THE RIVER
LIST's form (`fine::river_list`, chains of cells and candidate indices, sizes in sixteenths of an octave) emitted by both solves, its
honest size 32–44 KB a 16 m tile (+7–21 %) ACCEPTED (B342). OWED before the move: the backwater reaches' law (researched, then benched),
the fine beds by Dunne & Jerolmack's threshold channel (8 Pa named), the list in the raw and finished records, the crossings.
B343 (2026-12-02): Parker's channel with the BACKWATER HOLD (the threshold law benched and dropped); the 8 km world's dead-flat runs
measured (39 % of the large rivers' links) and their cause found (a lake or a full basin starves the dry chain below of rock); the
cure `Accommodation::lake_pass` coded behind its off switch, its solve owed (stopped for memory); THE LIST IN THE RECORDS (PROTO_MINOR
46), R1 on both hosts, R2's CHANNEL KERNEL (`fine::channel`: the narrower channels cut and folded at every rung, their water
`FineWater::River`); the first renders owed.
B343 continued (2026-12-02): R2's FIRST RENDERS at the savanna (the river drawn as water, ~30 m between sand banks; the owner: "Good,
more stands next"); THE LAKE PASS SOLVED (2 h 11 min alone on 10 cores) AND NEUTRAL — the large rivers' flat links −3 %, the long
runs 310 → 289, the steps 40 → 38 (`river_list --flats` reads the runs: most long ones are topsets a few metres over the sea or filled
lakes ending in a graded fall); the savanna's trunk graded but the planet barely moved; not adopted without the owner's word (the
rivers' design §13.4). THE OVERFILL (an overfilled lake filled to its level, then graded by the law) SOLVED AND WORSE (flat links
+8 %, the long runs 326): the level fills are the walk's (its fill from the chains and the full bodies' saddles), not the sweep's;
neither candidate adopted, the owner's word owed. The plain, gully and walker stands rendering (`stand_ground`: stands on the drawn
ground; the list's thalweg is the law's own solve's ground, ~13 m under it at the savanna).
R2's STANDS RENDERED (2026-12-02): A DEFECT CURED — the field's one-column water read dropped a narrower river's `River` answer, so no
creek had ever been drawn (`FineField::fine_water`; a test); the bench's law tiles re-keyed (the savanna's were solved before the list).
Now the plain's channel, the savanna's 9 m stream and 30 m river, and the gully's creek hold their water. FOUND, owed: the grass grows in
the creeks (the plants' placement reads no `River` water: the walker's creek hidden), a narrow stream draws as a flat grey band (no
ripple or glint at its size), the water tilts across a floor that slopes across the channel (the kernel reads each column's own ground).
B344 (2026-12-02): the 8 km flats REGISTERED (today's world stays; the walk's own fill a later generator item); R2's THREE CURES BUILT
(the section level across from its lower bank, the plants out of a river's water, the narrow water's waves; the rivers' design §14.3);
the seven stands rendered (the walker's creek shows; the gully's level among its boulders; the narrow water calm and grey — the
sheet's own shallow water). B345–B347: R3's STATIONARY WAVES BUILT (Dolcetti 2022 eq. 8 from each river's facts, fixed to the bed through
the waves' block; slow creeks flat by law) and KEPT — faint at the only calibration (no spatial height measured); NEXT the calm water's
reflection of the banks and trees priced.
B348–B349 (2026-12-03): THE CALM WATER'S REFLECTION prototyped (`VD_WATER_SSR=1`: the engine's transmission copy on the cameras, a vendored
transmissive-pass viewport patch, a mirror ray by the level surface with a roughness blur — the creek mirrors its far bank, blocky);
SHELTERED WATER'S LAW IN (`vd_client::shelter`: the wind-wave onset per body, the bank's calm lee, no Cox & Munk intercept on rivers — the
creek calm); R3's river word on the top's sheet (it had reached only the old one). One local commit; the reflection's refinement next.
B350 (2026-12-03): the calm water's reflection ON BY DEFAULT (jittered for the reconstruction; +1.5 ms at the creek in the capture's frames);
one local commit; NEXT the world move with the river list.

B351–B353 (2026-12-03): the moved world's stands rendered; the far river band was the reflection (a hit only where the ray crosses a drawn
surface: committed); the old world's tiles dropped; the precompute under the rivers' laws ~8× slower — stopped, the 128 m solve profiled.
B354–B355 (2026-12-04): THE 128 m ROUNDS SETTLE (the contact rule on the column the level resolves; the law's bounds and stage by a
bracketed root finder) and EACH CHANNEL'S OWN CARVE REACH (a 2 km silt trunk had hung the shard's solve for 2½ hours) — FINE_VERSION 21
ACCEPTED on the pairs (the savanna's layered hills lower, the plain ~5 m higher, rivers on new courses, the gully's form kept, its valley
~100 m higher); one local commit; NEXT the precompute alone (~1 day), the owner's window look, then the red reflection, then the clouds'
cost (B255/B256), then B215's order.
B356 (2026-12-04): the precompute measured ~2–2½ days (the lakes' scattered tiles first; a 128 m tile ~25 s on the full machine) and STOPPED,
version 21's tiles kept; the owner: develop on the bench, move the world only once in a while, and THINK THROUGH THE WORLD SOLVE'S SPEED
(a planet in two days is not playable). The live profile: the rounds ~59 % (the least-height walk 36 %), the rivers' laws ~25 %, the setup
12 %. NEXT the cuts that keep the bytes (benched), then every level's cost, a target and the options priced; then the red reflection.
B357 (2026-12-04): the speed study (`2026-12-04/world_solve_speed.md`; a typical land tile 19 s on ten threads, rounds median 14; the
rounds 44 %, the rivers' laws 39 %, the domain 13 %, every point solved 2.25×; the byte-keeping cuts no gain) — ALL FOUR CHANGES IN ONE
MOVE (the hold's iteration, the rivers' Newton steps, 3×3-tile blocks, the coarse start by the settle law; ~3×); THE RED REFLECTION FIRST.
B357 progress (2026-12-04): THE RED TRUNKS CURED (the engine's own SSR form: the hit's weight lowers the engine's sky reflection, the hit
added, nothing subtracted; the probes showed the blue channel under nought on the streaks; pairs sent). THE SPEED: B + D 1.5× a land
tile (12.7 s, rounds mean 21 → 12); A reaches the hold (mountains 78–134 → 9–39 m rms) but never settles — a quality change, reverted;
C a loss on mountains (0.65–0.70×) — not built (`2026-12-04/world_solve_speed.md` §6).
B358 (2026-12-04): B + D ARE THE MOVE'S SPEED (FINE_VERSION 22, pairs on the stands, the precompute on the owner's word); A VERY FAST
WORLD SOLVE OWED (D-SOLVE-SPEED, the owner will take it up again); NEXT the pairs, then the clouds' cost, then B215's order.
B359 (2026-12-04, "We need to fix those artifacts please - it absolutely unbelievable"): the far views' beaded gully forests, blotches and
pink bands are the canopy law's field (beads: the law between the 16 m cells' centres, B233; blotches: a far texel's sixteen points, B227;
the hard edge: a tree reads its own cell's water alone, B291). THE CANOPY PLANE built (`vd_client::ecotone`: the law at every 16 m cell
of a tile on its own nodes, the cubic B-spline near, the planes' means far; 1.1–2.0 s a tile on one builder) — its renders owed; the roots'
lateral reach researched beside; the black wedge at the horizon open.
B359's cures found and built (renders at the glacier's far views, 2026-12-05): the plane changed no pixel — the beads were (a) the canopy law
read in 0.25 K buckets and nine strata (the treeline in ~38 m terraces of height; now the years' share exact and the buckets blended) and,
above all, (b) THE SHADER drawing the plants from the material texels (3.875 columns, 62 m at those distances), its level line through
their bilinear field lobed at the texel; now THE FINE PLANTS WORD (`MaterialMap::g`, one texel a piece column, the own level's grid): the
crowns' cover over the soil the rock leaves, the bare rock and the crowns' kind, from the canopy plane and the placed rock by the B-spline;
the floor's litter split and colour moved by its fine litter share. THE BLACK WEDGE was the far sea drawn in the engine's transmissive
phase (the reflection's route): only the water pieces at rung 5 and finer take it (`WATER_SSR_TOP_RUNG`); the ray's span rule beside.
Roots' lateral reach researched (RSIP, Tumber-Dávila et al. 2022: 7–18 m — one 16 m cell; registered, not built).
B360 (2026-12-05, "let's work on the far distance trees and vegetation … even the spheres are not believable at all"): the gully
lines were the conifer strips (rays from the shot onto the stored ground: the meshes end at 400 m, the crown spheres at 2.5 km, the
strips 4.8–6.2 km off were one flat 8 m cover colour). THE FAR PICTURES built (`try_trees::oct_on`, `VD_TREE_OCT=0` the control): each
variant's own level-0 mesh baked by Cycles into 12 × 12 hemi-octahedral frames (`oct_bake.py`, the archive's script folder; colour with
coverage, normal with depth; 45 variants, ~1.5 min each), mipped per frame with Castaño's coverage held, drawn as ONE quad a tree in the
trees' own pass (`tree_pass.wesl` IMPOSTOR: the three frames round the view blended, each stepped by its depth, the surface's own depth
and motion written, lit by the deferred light, casting into the cascades); a tree its mesh to the meshes' band (160–400 m by its own
draw), its picture past it, the term only what the far band drops; the crown spheres retired under it. MEASURED at the south far view:
the near ring to 2.5 km draws ~185 000 trees as themselves (the conifers and their shadows on the slope seen one by one), the late
frames' mean 67 ms against the crown spheres' 79 ms (the control, `VD_TREE_OCT=0`); to 7 km (`VD_TREE_OCT_FAR=1`: the far tiles' very
trees over 3 px kept as tiles) ~3.0 million drawn of 5.3 million held — ~110 ms and the ground's loading starved, and the far tiles'
trees held but not drawn alone cost the frame ~50 ms: too heavy on this Mac, off by default. THE FAR BAND past 2.5 km keeps the far
ring's flat cover — the owner's word owed on its form.
B360's far band (the owner on the far band's question: "I need to have a solution to make it believable, including far view. And it
should be not flat, with shadows and correct lighting. Maybe there are ways to make it beautiful and cheap enough?"; on the near
pictures' shots: "far from good"; "Commit and push to perf": `8d71284c`): THE FAR TILES' TREES ON THE GPU (`try_trees::far_batches`,
`tree_pass.wesl` OCT_FAR: each far tile's visible trees — over 3 px from the near band's start, their stems under no crown a quarter
taller, `crowns_seen` — uploaded once by variant and reach class, the vertex stage choosing each tree against the near band's same
curve, a far tree one frame and two reads) — MEASURED to 8 km: 3.6 million uploaded, the ground's building STARVED (its pending
pieces swinging 0 ↔ 2 500 for 20 min, the detail atlas holding 934 pieces against the control's 3 531): THE CARD BUDGET (F9) reads the
card's time from the wall clock where the device has no timestamps (this Mac), so any GPU load is charged to the terrain's builder;
the far pictures cut to 4 km and THE FAR CANOPY'S RELIEF built in the ground's term past 3 km (the view's ray stepped back over the
far ring's 8 m crowns: the strip raised toward the eye, lit by its slope toward the star) with THE FAR CROWNS' SHADOW on the ground
past 1.75 km (the star's ray over the same crowns) — as first written they too starved the ground (late frames 93 ms against the
control's 68); cut to one fetch a step and run only near forest, timed with bench switches (`VD_SURFACE_PARTS_OFF` 67108864 the
relief, 134217728 the shadow). Captures taken while the ground has not loaded show its coarse rows and are not judged.
B360's GPU culling (the owner, on the open methods — Ghost of Yōtei's million far items culled on the GPU to ~60 000, octahedral
impostors, Bruneton & Neyret's far forest: "Let's go with GPU-driven culling. We need to draw all to the horizon"): THE FAR TREES ON
THE GPU (`vd_client_render::far_trees`, `far_cull.wesl`, `tree_pass.wesl` OCT_GPU) — each far tile's visible trees written ONCE into
one store of 4 096-tree chunks (eight words a tree: its foot from one far anchor, scale, turn in four signed bytes, stretch and
height as halves, variant, draw; 4.2 million trees, 128 MiB), freed as the tile leaves; each frame a compute pass reads every tree
against the main view (the near ring's band, the far fade 7–8 km, three pixels, the frustum) and appends the kept to its variant's
list, counting its indexed indirect draw; one draw a variant through the list. ★ CORRECTION (the same day): the cull never compiled
until the evening (its uniform and its entry point both named `cull`, the pipeline cache's "failed to process shader" not searched) —
every GPU timing and the "carpet" before it drew NO far tree (the carpet was the far crowns' shadow march on the bare slopes); then
three more faults found running it: the counts' buffer lacked its copy usage (a validation error ended the client), the pyramid's
shader was not embedded, and THE PYRAMID READ THE DEPTH STRETCHED (the picture renders at the reconstruction's 0.67 into the
texture's corner — `MainPassResolutionOverride` — while the viewport states the whole: every far tree over two thirds of the
screen's height culled, a straight horizontal cut). G2 BUILT: THE DEPTH PYRAMID (`far_pyramid.wesl`: the view's depth after the
prepass reduced to the farthest depth a texel, at the main pass's own size; the next frame's cull projects each tree's sphere with
that frame's matrices and far frame and drops it where it stood wholly behind) — MEASURED: 3.5 million far trees held, 458 000
drawn without occlusion, ~300 000 with. AND THE SCENE'S INCOMPLETE PICTURES (the no-sun captures): the terrain no longer forgets the
realm the picture is composed in, nor anything on an empty scene (the home planet's forgets 72–236 a run → 0), and the star's row
stands through an incomplete picture. ★ ITS CAUSE (the same evening): THE HOME PLANET'S SHARD TICKED AT 400–650 ms (budget 20 ms)
from its first second — 94 % of the tick rebuilt fine tiles' river channels as the store read them back (B343's `insert_rivers` on the
tick); the window's frames lapsed at the gateway and emptied the client's scene. The channels now build on the shard's workers and,
in any book, at their first read (the client's network thread built them too: slow steps to 629 ms) — the tick 5.6–20 ms after, no
incomplete picture in a run. THE FAR TREES SEEN WHOLE (the first clean shot, `far_s_oct21`): ~300 000 of 3.5 million drawn, the
late frames' mean 70 ms; the far slopes read as an open woodland's closed look at a grazing view (a median far tile holds 5 352
visible trees a km², the 90th centile 35 000 — the law's cover ~0.25 and up) — the control drew the same slopes bare past 2.5 km
(B309's pattern carried merged crowns only), so the far term past the trees' reach is the next cure (it reads bare: a line at
8 km). ★ ITS CAUSE MEASURED (the same night): the ground's canopy word (the bench's switch 8388608 painted it) stood at nought on
every open slope while the far tiles' trees read the law's share 0.26–0.80 at their points — the word was the forest FLOOR's
litter (`substance::texel_words_plants`: "the floor's shares ARE the crowns' cover"), true until B325 made the herbs' light law the
default (`litter = c·(1 − herbs)`): an open canopy's floor is herbs, so its word read bare and the far term drew no forest there
since B325 (the control's gully strips were the dense stands whose floor stays litter). CURED: the texel carries the crowns' own
cover and broad-leaf share (`ecotone::CROWN_COVER`, `CROWN_BROAD`) and the word reads them (a test pins it). ★ AND THE SECOND
CAUSE, THE REAL ONE (a probe reading both ways at the same places with one field, `VD_DEBUG_FAR_CANOPY=1`): the texel's crowns read
0.62–0.78 there (the trees and the shrubs' belt) — the word was nought because the GROUND DRAWS THOSE SLOPES AS BARE ROCK (the soil
law's placed rock, B256) and the word is the crowns on the soil; the TREES NEVER READ THE BARE SHARE (the rocks do, `bare_cell`) —
they stood on rock the ground drew bare: scattered on grey near the eye, a closed carpet past 3 km, the far term bare. TRIED: the
trees on the soil (the law's share times one less the soil law's placed rock) — every node there reads exposure 1.00 and the placed
rock 0.975–1.0, so the whole forest went (the river cells' few trees left; `far_s_oct25`). KEPT: today's tree law (the canopy
law's water, on rock too — rock forests root in weathered bedrock, Rempe & Dietrich 2018), and BOTH canopy words (the texel's and
the column's `fine_word`, which carried the litter too) are now the crowns' own cover, no soil limit — the far term draws what the
trees draw. ★ B361 (2026-12-06, "Research first" / "Textured far canopy"): THE ROCK FOREST'S LAW researched at source (the trees'
water in weathered and fractured bedrock against the deficit their roots bridge) and benched with renders BEFORE the far-view work
goes on — the trees stay on the rock meanwhile; THEN the far canopy textured as the trees' own fold, its tone measured against the
impostors (the far term today: a flat dark band, jagged edges, a bare gap before it — `far_term_defects.jpg`). ★ THE RESEARCH
(`docs/investigation/2026-12-06/rock_forest_sources.md`, read at source where marked): the two laws speak of different things —
the soil law of the MOBILE regolith, the canopy law of the trees' water, which on Earth sits mostly in IMMOBILE weathered rock
(Rempe & Dietrich 2018: 280 ± 140 mm under 30–75 cm of soil, 4.7× the soil's; Klos 2018: ~1 400 mm in the Sierra's 15 m of
weathered granite; McCormick 2021: `S_r = S_soil + S_bedrock`). THE LAW: the trees' deep layer the smaller of the climate's need
and the ground's store below the grasses' roots, `w2 = min(S_R − w1, S_sub)`, `S_sub` the soil below them plus the rock's store
— today's form the "rock holds all the climate asks" end. Its open input is the weathered zone's thickness (Rempe & Dietrich 2014's
drainage law closes it for two sedimentary rocks only; the glacial reset needs the ice's cut per point). THE BENCH'S STEP 1 (the
span before any thickness law): the rock's store bracketed by Earth's readings — 0, 150, 1 000 mm (`VD_BENCH_ROCK_STORE_MM`) —
beside today's and the soil-only try, at the south view. ★ MEASURED: THE BRACKETS CHANGE NOTHING THERE (`far_s_rock0` byte-near
today's; the far tiles' trees the same to the decimal). `VD_DEBUG_CANOPY=forest` read why: the forested points run in Walter's
WET regime (water 493–633 mm, demand 876–911 mm, the water over the grasses' light limit 1.5–2.7×; tree share 0.83–0.92 from the
light's surplus, the deep share only 0.34–0.39) — the storage law caps the deep layer alone — AND their topsoil is full: the 16 m
soil law the canopy law reads finds soil there. THE BARE DRAWING IS THE 8 km NODE'S STEP (`substance::node`): a node is whole
province rock past `E/P₀ = 2` (DiBiase 2012) at Tennessee Valley's `P₀` 77 m/Myr, or past tan 35°, while the 16 m soil law runs
on the Oregon Coast Range's 268 m/Myr — the two soil laws disagree, not the trees and the rock. The 16 m law's own drawing exists
as a bench switch (`VD_BENCH_ECOTONE_SOIL=1`) — MEASURED inert under the canopy law (it acts on the older path alone). ★ B362
(2026-12-07, "16 m soil law decides") BUILT (`vd_client::ecotone::one_soil`, the default; `VD_BENCH_NODE_ROCK=1` the control):
wherever the 16 m level is held a cell is bare by its own steady-soil law alone (every node's threshold the law's own line, the
potential at or under nought — no exposure placed); the canopy plane carries each cell's bare share (`P_BARE`) and its crowns and
shrubs on the soil it leaves, so the trees, the shrubs, both canopy words and the far texels' bare rock (the plane's means past
the 16 m rungs, B227) read one soil; the node's step only where no fine level is held. RENDERED (`one_soil_sheet.jpg`): the
forest unchanged (the far tiles' median 5 344 trees against 5 352), the near ridge grey rock → flat brown, the law's isolated bare
cells pale blotches. ★ B363 ("Keep, cure both"): (1) THE OUTCROPS CURED — under one soil a fine column carries the 16 m law's soil
potential about its bare line (`ecotone::fine_potential_byte`, the code's top bit `FINE_LINE_FLAG`) and the shader draws the rock
inside the line with a narrow edge: each bare spot a small crisp rock shape where a pale oval two texels wide stood
(`soil4_zoom.png`). (2) THE BROWN RIDGE MEASURED, NOT BARE: its texels hold 0.85 plants (sward 0.54, litter 0.30; the 16 m law's
bare 0.02) under ~0.7 woody crowns, nearly all shrubs (B321's belt; willows on the wet ground) — the brown is the shrubs' flat far
term (the crown bake's "shrub" kind times B323's fold; no season in it) past their meshes' 3 px: its cure joins B361's textured far
canopy, for the shrubs as for the trees. ★ THE FAR CANOPY, SLICE 1 (B361's "Textured far canopy" begun): the bare V between the
pictures and the term was the cover of the trees under their least pixels (3 px: 10 m at 2.9 km, 20 m at 5.8 km) that no picture
draws and the term drew only past 7 km — each far texel now carries the cover of its crowns under 10 m and 20 m (`FAR_CLASS_M`; the
law's share moved out of the texture) and the term draws, at each pixel's distance, the share of its crowns under that distance's
least pixels (`far_dropped_at`) — the V gone (`gap1_pair.jpg`). THE TONE MEASURED (`tree_fold.py`, the trees' pictures over the
term alone `VD_TREE_TERM_ONLY=1`, the 3–6 km slopes): the pictures 1.59 / 1.49 / 1.04 (R, G, B) the term's, 2.08 / 1.84 / 1.15 at
their middle rows — before any fold the pictures' own tone against the meshes is measured (the conifer stand, `VD_TREES_REACH=1`).
★ MEASURED (300 m over the glacier stand's forest, a pose made for it): THE PICTURES ARE THE MESHES' TONE (0.98–1.00); the term
against the pictures nearer than 1.75 km 0.93–1.13 / 0.99–1.07 / ~1.00 by view zenith (50°–80°, the sun behind) — so the twofold
gap was not the crowns' tone: THE FAR CROWNS' SHADOW (B360's march) scaled the whole pixel's direct light after the term composed it,
shading the crowns' sunlit tops as if they stood on the floor. CURED: the march shades the ground alone — the open ground between
the pictures whole, the floor under the term's crowns only for the pictures' share of them (the term's layer model shades the rest);
the far view's gap 1.59 / 1.49 → 1.23 / 1.22 (`gap3_pair.jpg`). WHAT REMAINS (1.3–1.4 at 3–5 km): the far pictures cast into no
cascade, so they stand unshaded by each other where the term's layer shades its crowns — their shade owed (a per-tree sun share from
the local crowns toward the star in the tree's free word), no fold applied yet. ★ THE MEMORY (found on the way): the shard kept the
channels of every tile it read back (built eagerly on the worker by the tick's cure) — ~2 000 tiles, its heap 20 GB in a minute,
the machine's swap to 22 GB and the disk to 1 GB; the shard's channels are now built at their first read as the client's (the shard
14 GB at most, the session whole). Run controls for captures: `VD_FINE_SOLVES=held`, a memory watchdog (`front_renders/mem_watch.sh`). ★ THE FAR RELIEF MARCH OFF BY DEFAULT (B363; the bench's switch 67108864 turns it on): its band is the pictures' own, past
it nothing to march, and at the far ring's edge its 8 m crown columns stood as a comb while its trees-only raster drew the shrubs'
belt bare ochre (`norel3_top.png`). ★ THE STAR'S PATH ON THE SLOPE: the term's layer counts the star's path through the crowns
against the ground's normal (a slope turned from the star shades its canopy; Schaaf, Li & Strahler 1994), the view's gap by the
vertical as the pictures draw it (counting both on the slope revealed the floor on every slope facing the eye: the far forest
red-brown, refused, `slope1_pair.jpg`); at this stand's high sun behind the eye the change is slight (`slope2_pair.jpg`), as forests
read flat under such a sun. The bench's switch 536870912 restores the vertical. ★ B364 ("Ring to ~18 km") BUILT: the far ring of the law's own trees
reaches 18 km (`try_trees::FAR_REACH_M`, a 40-tile ring, the shader's fade 17–18 km; a test holds both sides and every wanted tile
in a slot of its own), the pictures' reach kept at 8 km (`OCT_FAR_M`; past it a far tile keeps its raster alone). MEASURED at the
glacier's south view: 957 far tiles filled in 6.5 min after the ground (226 in 1.7 min before), no memory stop (swap 3.5 GB); the
forest at 8–14 km takes the very trees' clumps and gaps (the dormant floor in its clearings), a closed canopy stays even as the law
draws it (`ring18_pair.jpg`, `ring18_top.png`). OPEN: the capture does not wait for the far tiles (the shot ~at the last tile). ★ THE FAR TREES' FLICKER MEASURED (2026-12-07, the owner: "do we have a
flicker effect when we move, come closer or distance? It should be very seamless"): AT A STILL EYE the far pictures twinkle — over 4 s
(110 frame pairs) 921 pixels step 4+ levels, 196 past 8, the largest 31 (`flicker_stats.sh`, the frame pairs' running maximum),
nearly all in the forest at 2–6 km where the pictures are smallest, in the reconstruction's 18-phase jitter cycle (8·(1/0.67)²): at
three pixels of the 720-row reference view (= the render's rows at 0.67) a far conifer stands ~1 render pixel wide. A six-pixel
least far picture (the far pictures' own `OCT_LEAST_PX`, a bench) cuts it to 58 / 2 / largest 16, but past ~3 km the pictures go
and the ground's term that takes them reads far darker (`least6_zoom.png`) — THE PICTURES ARE THE BRIGHT ONES: past the near ring
they receive no shadow map (no neighbour's shade, no self-shade inside the crown), near the eye with their cascades they read as the
term (0.93–1.13). OPEN (the owner's choice owed): the far pictures' shade, then the sub-pixel pictures retired; the flights
(approach, recede) not yet recorded — the first two lost to the capture script's cleanup (cured), the third stopped by the memory
watchdog (client 22 GB + shard 14 GB). The bench constant stays at three. ★ B365 ("Measured shade") MEASURED: the near pictures (300 m over the
glacier's forest, nearer than 1.75 km) with their shadow maps over the same without (`VD_BENCH_PICTURES_UNSHADOWED=1`, the receiver
bit cleared): the sun behind 0.97 / 0.97–0.98 / 1.00 at 50°–65° (1.04–1.07 at 80°), facing it 0.96–1.03 / 0.99–1.05 / 1.13–1.20 —
a shadow cannot brighten, so the bench changes more than the shadows (its blue unread); the shadows' own share at most ~3–4 %:
THE FAR PICTURES' BRIGHTNESS IS NOT THEIR MISSING SHADOWS, no table applied (`picture_shade.txt` not written; the loader stays, one
where none). THE SUSPECT: a far tree reads one frame at a level of ≥ 8 texels a side and its mean normal there was made unit — a
crown's facets averaged to one face toward the eye, lit as one (a hemisphere's facets 2/3 of its unit mean's light with the star
behind the eye); the length kept as the picture's star share (`OctSurface::spread`, the G-buffer's star byte;
`VD_BENCH_PICTURE_SPREAD=0` the control), benched against the term at the far view. MEASURED: the spread darkens the far pictures ~5 % (0.94 / 0.95 / 0.98) —
not the gap. ★ THE EYE'S ADAPTATION CONFOUNDS EVERY TONE PAIR: each render is exposed by its own view, the pictures' render 0.928×
the term-alone's (the sky's ratio) — every earlier pictures-over-term reading (the grass's B314 too) carries it. AT EQUAL EXPOSURE, on
the picture pixels alone (`tree_fold_table.py` with B scaled and a step floor), the far pictures read the term's 1.08 / 1.22 / 1.15 at
50°, 1.36 / 1.40 / 1.19 at 65°, 1.06 at 80° (the sun behind, 1.6 km up, 2–8 km) against ~1.0 near at the same zeniths (300 m up,
nearer than 1.75 km) — THE GAP GROWS WITH DISTANCE, so a fold by zenith alone cannot hand over seamlessly; its cause open (the far
branch's one frame at a clamped level, the floor seen between small pictures, the reconstruction's clamp on sub-pixel crowns). ★ B366's BENCH (the eye's adaptation off, `batches.sh`): at equal exposure the far
pictures read the term's 1.50 / 1.50 / 1.22 on the 3–5 km slopes (1.47–1.53 at 65°); with the reconstruction off 1.34–1.53 at 65°,
1.58–1.62 at 80° — NOT the reconstruction. THE CAUSE FOUND OFFLINE (`oct_lambert.py`: a bake's frame nearest a view, the covered
texels' mean max(n·l, 0) for a star at each zenith — the crowns' table's own measure): the pack's foliage normals face up (+0.8
mean), so a picture lit by its normals alone takes fir at view 65° 0.82 / 0.85 / 0.73 / 0.59 / 0.41 (star zenith 0 / 30 / 50 / 65 /
80, behind the eye) against the crowns' table's Cycles E 0.23 / 0.37 / 0.42 / 0.47 / 0.30 — pine 2.0–3.6×, fir at 80° 1.2–4.5×,
facing 1.5–2.8× — near one only at the hot spot: THE CROWNS' OWN SHADE (path-traced in the table, absent from the pictures and from
the meshes past the shadow maps' fine cascades, ~54 / 216 / 868 / 3 476 m bounds, 2.6 / 10 / 42 / 170 cm texels). ★ B367 ("Crowns' own shade") BUILT: each variant's own shade from its bake at load
(`try_trees::unshadowed_light` over its frames' covered texels, `own_shade_table` = its kind's Cycles E over it, `[side · 25 + view ·
5 + star]`), carried in its look's uniform (`tree_pass` group 3 binding 4), turned in the vertex stage into one factor a tree by the
view's and the star's zeniths and the star's side (`own_shade`, the tint's fourth word), ramped in over 216–868 m (the second and
third cascades' bounds), and laid on the G-buffer's star byte (the far pictures' times their facets' spread); `VD_BENCH_OWN_SHADE=0`
the control. READ at load: fir 0.25–0.90, pine 0.25–0.62, beech 0.31–0.90 of their unshadowed light (view 65°, the star behind). THE
SHRUBS LEFT AT ONE (their bake's two-sided leaves keep back faces' normals — a grey willow 0.06 of a plane's light under an overhead
star, its table would brighten it to 3.3×; their tone has B323's fold) — registered. MEASURED at equal exposure: the far pictures
0.89 / 0.99 / 1.03 of the term on the 3–5 km slopes (1.50 / 1.50 / 1.22 before; 240 000 → 54 000 pixels drawn differently), by
zenith 0.84–1.06 — THE TONE GAP CLOSED; the pictures 0.63 / 0.66 / 0.83 of their old light. The B365 shade loader removed. THE STILL
FLICKER with the own shade (the far view, 4 s, `flicker_stats.sh`): at three pixels 94 / 4 / 1 past 4 / 8 / 16 levels, the largest 16
(921 / 196 / 17, 31 before) — the tones matched, a sub-pixel picture no longer stands off the term; at six pixels 97 / 5 / 1, 16 —
the same floor (the rest on the near ridge's sparse trees against its bright floor at 1.6–2.5 km and the snow line's edge), the
same look (`own_3v6.png`), the frame cheaper (67 against 81 ms headless): SIX PIXELS KEPT as ruled (`try_trees::OCT_LEAST_PX`, the
shaders' the same). Renders: `own_shade_sheet.jpg` (the far view and 300 m over the forest, before and after). THE FLIGHTS
recorded (`measure_f.py --move-fwd/--move-vert`, 180 consecutive frames at the capture's ~13 fps): level over the valley toward the
glacier range (`flyin3.mp4`, its forest band 2× `flyin3_zoom.mp4`) and receding up from 1.6 km until every far forest is the term's
(`flyout2.mp4`, `flyout2_zoom.mp4`); for the owner's eye — no automatic count in motion holds here (the capture's frames are spaced
unevenly in time, so a frame's second difference does not cancel the motion; `pop_run`'s reprojected floor 53–68 levels at 12 m a
frame). An approach along the pitched view went into the near ridge (the dev eye has no ground contact) — redone level. OPEN: pale
violet flecks with ochre rims on the shrub belt's slopes (on the ground; perhaps the law's small outcrops in shade — unread).
2026-12-08 (the owner on the flight toward the glacier range: "in the end of the first flight there is sudden light up of the tone of
the soil … in general the Color of it changes while you are approaching, while Color of the trees are good"): MEASURED. (1) THE
LIGHT-UP IS THE EYE'S ADAPTATION — a sky corner (no ground in it) 125 → 88 → 127 levels over frames 155–166 as the snow ridge fills
half the view and leaves it (τ 0.1 s in daylight, both ways); the same flight at fixed exposure (`VD_EYE_ADAPT=0`) holds 125–126
levels and shows no jump (`adapt_pair.mp4`). (2) THE APPROACH'S COLOUR CHANGE IS THE GRASS'S AND THE SHRUBS' FOLDS (B314, B323): no
clump, rock or shrub mesh is drawn on this flight (the eye 400–1 900 m over the ground), so the mountain's slopes are the terms
alone, each times its fold by the view's zenith and the star's side (grass 0.30–1.99, shrubs 0.58–2.41); the flight flown twice at
fixed exposure, the folds kept and removed (libraries linked without `grass_fold.txt` / `shrub_fold.txt`), paired by the eye's
position: the ground's lower half with the folds 1.08–1.43 × in red, 1.03–1.30 in green, 1.00–1.09 in blue of the same view without
them, rising from 1.08 at 4 km flown to ~1.4 from 8 km on — the slopes brighter AND redder by where the eye stands
(`fold_pair.mp4`, `fold_pair_aligned.jpg`). Both folds multiply THE WHOLE PIXEL (`ladder_fade.wesl`: the grass's `cl.paint * fold`
over its soil, rock and snow shares; the shrubs' `t.paint` over the floor between them): the shrub belt's snow 1.07–1.19 in red and
green, 0.83–0.98 in blue (cream) with them. Their swings are the near meshes' and clumps' own light without their own shade (B367's
cause; the shrubs' 2.2× from above is the trees' 2–4.5×), carried into the far ground. The willows' bake normals turned to the eye
(as the mesh shader turns a back face) give a billboard's light — 0.60–0.75 of a plane's with the star behind, ~0.01 facing it,
against the shrub kind's Cycles 0.2–0.5 both ways (`oct_lambert2.py`): no own-shade factor can carry a willow; the dwarf pines' normals
are the trees'. The owner's ruling owed.
★ B368 ("Drop folds, fix near" / "Research the recovery") BUILT on the bench (`client-v22-b368b`): THE THREE FOLDS DROPPED (B314's grass,
B323's shrubs, B363's trees — the crowns' table 161 → 141 `vec4`s, the grass table 152 → 142; the far grass and shrubs their bakes' own
light); THE SHRUBS' OWN SHADE (`try_trees::crown_kind_of` the shrub kind; `leaf_light_of`: the shrubs' normals turned to the eye as their
meshes draw them, ★ the grey willows' leaves PASS THE LIGHT — `tree_pass.wesl` `PASSES_LIGHT`, the measured broad leaf's T/R (1.10, 1.09,
0), the grass blades' rule — in place of rebuilt normals, as the crowns' bake renders every leaf: their light facing the star 0.01 → the
light through them; the table carries its ramp in words 50–51, the trees' 216–868 m, the shrubs' whole from the eye — B323 measured
their meshes inside the first cascade 1.9–2.4× the term); THE CLUMPS' OWN SHADE (`try_grass::clump_light` from each variant's finest
mesh — the packs' blades face up, +0.85–0.95 — and the bake's blades' light at the sward's baked green, each clump dithered between the
two nearest greens, `green_bin`; whole from the eye); THE EYE'S TWO LOOPS behind `VD_BENCH_EYE_SLOW_S` (`vd_client::eye_adaptation::
two_loops`, Snippe, Poot & van Hateren 2000; `docs/investigation/2026-12-08/eye_recovery_sources.md`). MEASURED at the 4 800 m plateau
(poses 1773 / 1775 / 1778, the star 30° up, fixed exposure, the shrubs' meshes against `VD_SHRUB_TERM_ONLY=1`): from above the meshes
1.6–1.8× the term (1.9–2.4 before); at a graze, the star behind, 0.65–0.9 near, 0.79–0.96 over the handover's 60–220 m; facing it
0.9–1.0 near, 1.2–1.3 over 60–220 m (the willows' leaves glowing against the star); past 220 m one. THE REST IS STRUCTURE, not light: the
term draws an even olive where the meshes leave sunlit soil between them from above and glow facing the star — its cause benched next
(the owner's word owed). No grass on the plateau (0 clumps): the clumps' handover read at B318's savanna stand.
THE PLATEAU BEFORE AND AFTER (the committed client against B368's, fixed exposure): the near shrubs 0.96–1.0 at a graze (the dwarf pines'
own shade ~1 at that view and star), 0.83 from above (the leaves 4–7 levels darker); past their 220 m handover the term without the fold
1.16–1.37× (the dropped fold had darkened it 0.61 in green to the meshes at a graze). THE EYE'S TWO LOOPS ON THE FLIGHT (the control and
τ₂ 30 s flown whole, paired by the eye's position; `eye_e0_e30.mp4`): the snow ridge's dip −1.38 → −0.74 stop at its deepest and the
light-up after it halved (two frames on −0.57 → −0.37) — as the study predicted; τ₂ 1.6 and 5 s NOT FLOWN: their sessions passed the
watchdog's bounds (the swap's 14 GB, and the disk's 8 GB when the swap grew onto it), again with the live fine solves held. THE CLUMPS'
OWN SHADE NOT YET MEASURED: B318's savanna stand is a beech wood on today's world and the plateau holds no grass (0 clumps); the
savanna walker's stand (poses 1885/1890, ~510 000 clumps) drew once with the clumps, its term-alone and committed-client pairs each
passed 14 GB of swap within four minutes, alone in their sessions. The bench binaries the wake login needs (`client-r2`) briefly moved
to the archive with the old ones (the home realm then never woke: three captures without a picture) — restored.
B369 τ₂ AT SOURCE (`eye_recovery_sources.md` §6): NO SOURCE MEASURES THE SLOW HALF'S TIME CONSTANT FOR A LUMINANCE STEP IN DAYLIGHT —
Reeves 1998 bounds it over 1.6 s, Snippe 2000 "considerably larger than 1 s", Hayhoe et al. 1992's steady state at 10–15 s (τ₂ ~2–5 s
inferred, abstract only); the one fitted exponential of a slow photopic stage after a step is Rinner & Gegenfurtner 2000's 28 s (a
half-life of 19.6 s, CHROMATIC steps at equal luminance, 26 cd/m²; their fast phase about half, as the two loops' split); Baker 1949's
luminance onsets fit 12–57 s (median ~22 s; our fits to his tables). The bench flew τ₂ 30 s. The price at 28 s: a dive from 5 000 to
330 cd/m² still 1.3 stops dark at 30 s. The owner's word owed (28 s marked a chromatic calibration, or Hayhoe 1992 read in full first).
B369 THE SHRUBS' TERM BENCHED (the plateau, poses 1775 from above and 1778 at a graze facing the star; `client-v22-b369`/`b369b`): THE
CROWNS' LIGHT MATCHES — the term's crowns against the meshes' leaf pixels within 5–30 % (the own shade, B368). THE PLACEMENT HOLDS ITS
LAW — `VD_BENCH_SHRUB_STATS=1` over 120 rectangles: the cells' cover 0.79 (the stands' 0.79), the drawn crown discs 1.34 deep over the
ground against the law's −ln(1 − c) 1.58 (85 %), the crowns the law's 2.26 m (tall shrubs, 4 m²); a capped point level REFUTED (the
ladder's rung 0 is 1 m: four candidates a square metre; the further-levels change built and REVERTED). THE CAUSE: THE CROWN'S SHAPE —
the crowns' table reads each kind's opacity by angle off the pack's native willows (about as tall as wide: k_o 0.19 from above, 0.38
at 60°, 0.40 at 80°), but the law draws its crowns FLAT (0.7 m tall, 2.26 m wide, the meshes stretched ~2.5× wide): a flat crown's
shadow on the ground is its own area at any sun and its slant view little more than its top, so the term over-shades its floor along
the star (at c 0.79, the star 60° off the zenith: ~12 % of the floor sunlit against ~54 % under flat crowns — the meshes' bright soil,
29–38 % of the view from above, the term an even olive) and over-covers at a graze (the meshes' soil 17–30 % of the view at 60–220 m,
the term's none). (The bench's floor-alone / crowns-alone bits 268435456 / 1073741824 do not part the term cleanly: the floor's sunlit
share and sky are the pixel's own and stay in both.) THE CURE PROPOSED: the term's opacity by angle and its floor's path to the star by
the law's own crown aspect (a spheroid's projection, the law's height over its crown's width against the bake's crowns'), the bake's
top-view opacity kept; renders after.
★ B370 ("Opacity by the law's shape" / "Adopt 28 s, marked") BUILT (`client-v22-b370`): THE TERM'S CROWN OPACITY BY THE LAW'S OWN CROWN —
a crown drawn `s = (d/h)_law / (d/h)_pack` wider for its height than the bake's is the bake's crown seen at `θ′`, `tan θ′ = tan θ / s`,
its opacity `k(θ′)·cos θ / cos θ′` (`ladder_fade.wesl` `law_stretch`, `law_k`; the view, the sky and the star's paths and the near
pattern), the pack's crown each kind's mean (`try_trees::pack_aspects` from `crown_shapes.txt`, the bake's own fold of the variants, in
the crowns' table's free word), the law's a tree's `1/(trunk + 1)` and a shrub's LPJ-GUESS crown over its height — THE TALL SHRUBS
THEIR OWN CODE (`ecotone::TALL_SHRUB_CODE` 6: 4 m² crowns, the low 5: 1 m²; one crowns' kind); one at the top view and wherever `s`
is one. THE EYE'S TWO LOOPS THE DEFAULT, τ₂ 28 s (`vd_client::eye_adaptation::SLOW_LOOP_TAU_S`; `VD_BENCH_EYE_SLOW_S=0` the one loop
before). MEASURED at the plateau (the meshes over the term alone, fixed exposure): FROM ABOVE 0.86–1.15 (1.47–1.73 before) — the term's
floor seen and sunlit as the meshes show it; at a graze with the star behind 0.70–0.87 near, 0.75–0.82 over the 60–220 m handover
(0.79–0.97 before: the term's crowns now shade each other less toward a 60° star); facing it 0.89–1.0 near, 1.1–1.46 over 60–220 m (the
meshes' leaves' whitish sheen against the star — the bake rendered its leaves diffuse and translucent alone, no specular).
`b370_shrub_term_sheet.jpg` (each row: the term before, the term after, the meshes; from above, star behind, star facing).
THE DIVE PAIR (B370's eye; the water stand's pose 1820 from 28 m over the sea floor down into the water, 4 s; `dive_pair.mp4`): today's
one loop holds the view under the water at levels 55–70 (re-lit within a fraction of a second); the two loops at 28 s take half the step
at once and the rest over the slow loop — the view sinks to levels 14–21 as the eye goes down (a deep navy), the published "entering a
dim room" — B335's approved underwater look CHANGED; the owner's look owed. The ridge pair at 30 s (`eye_e0_e30.mp4`) stands for 28 s.

2026-12-08 (the owner: "film the descent from the orbit to the stand on the surface, just to see if we have any flickering anywhere. And
another one with the flight over the surface with slow descending"): FILMED on `client-v22-b370`, the live fine solves held
(`OCT_FINE_HELD=1`), the stored world. THE CAPTURE'S PILOT: the eye's stick is a SPEED, not a push (`vd_sim::stub::dot::walk`: its
direction the camera's frame, `v = t·v_foot·(v_cap/v_foot)^t`, the ramp `max(v_prev, v_foot)·e^(dt/τ)`, v_foot 500 m/s, τ 11.1 s on the
dev cluster), so the pilot asks for a velocity by that law (the scratch `measure_f.py --pilot target:…|glide:…`, `--record-plan`: paced
at altitude, where the client draws far faster than a consecutive capture writes; consecutive near the ground, where a paced capture
waits on each write). THE DESCENT: 457 km along a −60° view from 400 km to 60 m over the glacier-valley stand (pose 1898), a braking
profile `min(4 km/s, √(2·20·d), d/5)`, then ~80 s still; 1 516 frames. THE GLIDE: pose 1898 pitched to −12°, 60 m/s, sinking 6 m/s to
a 400 m floor (281–1 613 m over the ground); 418 frames, one each 0.7 s (a consecutive frame's files cost ~600 ms there). THE LOCAL FLICKER
SCAN (each 4×4 block of a 384×216 frame against both neighbours: `min(|b−a|, |c−b|) − |c−a|`; a planted 4 % patch reads 4.5 levels, the
noise ≤ 1.6): orbit to 8 km NO flicker (one hitch of the eye's motion); THE STILL HOVER AT THE STAND NO FLICKER (~690 frames); the glide's
flags all motion (frames 0.7 s apart). FOUND: (1) ★ THE FOREST VANISHES WHILE THE EYE DESCENDS THROUGH ITS LAST FEW HUNDRED METRES — the
green share 0.19 at 340 m, 0.06 at 293 m, nought from 158 m to the stop at 62 m, back over ~1 s once the eye stands still
(`desc5_seq600.jpg`); before it (700–500 m) TILE-SHAPED RECTANGLES SWITCH between forest and bare frame to frame (`desc5_seq800.jpg`) —
a pop the eye sees; the cause open. (2) At 30, 5 and 3 km STAIR-STEPPED TILE REGIONS, steady, the forest absent in the light ones (the
canopy only where a 16 m tile is held; the coarser level draws no canopy — B227 broken; with live solves the forest would pop in tile by
tile) (`desc5_seq.jpg`). (3) The glide: steady straight-edged boundaries — a tan sparse-forest parallelogram in the dense forest
(`glide4_204.jpg`) and a pinkish band with a V-shaped dark region in the middle distance (B303's pink node blocks and the far ring's
edge) (`glide4_378.jpg`); pale soft blotches on the slopes. (4) At 100–200 km the rock and snow drawn as faceted straight-edged patches
(`desc5_f797` crop). Clips: `stripes/b368/descent_orbit_to_stand_s.mp4`, `glide_slow_descent.mp4`.
★ CURED (the owner: "Proceed with fixes"): THE VANISHING FOREST'S CAUSE — `tree_pass::queue_trees` skips a batch whose instances,
frame or look are not here, and `prepare_tree_batches` made them in `PrepareResources`, AFTER the queue: every new batch missed its
first frame, and a tile's regroup (its old batches despawned, new ones spawned, `try_trees` on an eye's move past `REGROUP_M` 4 m with
any tree's level changed) left the tile undrawn for a frame — the tile-shaped rectangles; an eye moving more than 4 m a frame within
the meshes' reach regrouped every frame: never drawn (and the slow creep at arrival kept regrouping: the forest filled over ~20 s).
NOW the batches are prepared in `PrepareViews` (after the assets and the meshes, before the queue): a new batch draws in the frame it
is made — the trees, the grass's clumps and the rocks (one pass). A/B on one short descent (pose 1993: 1.1 km along the −60° view to
60 m over the stand, the same pilot, `client-v22-b370` against `b371`): frames under 400 m with the trees' green share under 0.02 —
26 of 265 → 0 of 262; the green 0.60–0.63 from 345 m to the stop (nought from 173 to 70 m before; after the stop 0.24 → 0.61 over 20 s
before, 0.60 at once after). `stripes/b368/trees_descent_pairs.jpg` (before | after at 600, 300, 170, 110, 75 m),
`trees_descent_before_after.mp4`.
THE STAIR-STEPS' CAUSE (finding 2, and the glide's tan parallelogram): the canopy's water is the place's rain plus the run-on of its
upslope area on the 16 m ground (`ecotone::point_water`, the multiple-flow area in 16 m cells); on the 128 m tiles NO run-on (B297's
cost: "a halo of 64 cells reaches 8 km a tile") — on this dry planet the forests stand where the valleys gather water, so where only
the 128 m tile is held the law grades them open ground, and each 16 m tile's arrival pops a forest in (B227 broken). OPEN: the bench
(the 16 m cells' canopy folded to each 128 m cell against the 128 m law today and the candidates), then a lawful cure.
THE STAIR-STEPS MEASURED (2026-12-08, the fold reading `VD_BENCH_CANOPY_FOLD=1`, `client-v22-b371f`, 40 held 16 m tiles round the
glacier stand, 163 840 blocks of 8 × 8 cells): the 128 m law's canopy against the 16 m cells' fold — today 0.523 against 0.603, RMS
0.117 a 128 m cell (worst tiles 0.25–0.29); (d) the 128 m tile's own run-on in 16 m cells 0.633, RMS 0.051; (c) the expectation over
the drained areas' power law (β the tile's own 16 m run-on's, 0.70–0.96, mean 0.81) 0.560, RMS 0.065 — the coarser level reads the
forest some 0.08 thinner, NOT bare: the run-on is not the stair-steps' cause (registered as the 128 m level's own small bias). THE
CAUSE (stills at 3 and 5 km on the descent's line, poses 1994/1995, the canopy word painted, `canopy_word_3_5km.jpg`): the crowns'
KIND steps — `ecotone::Field::texel` and `fine_word` took the FIRST of the texel's four nodes holding a stand, so the term's kind (and
with it its look, sky and light, `ladder_fade.wesl`'s `term_look`) flipped along the node lattice wherever neighbouring nodes held
different kinds (conifer and broad-leaved), straight edges a node apart (B233 broken). THE CURE (`client-v22-b372`): THE CROWNS' TWO
KINDS BY THE NODES' WEIGHTS — `Field::stand_pair` weighs each node's stand by its bilinear weight times its stems (as each tree draws
its stand, `forest::tree_at`), the two heaviest groups' codes packed in the canopy word's code byte (`StandPair::code`: the first in the
low three bits, the second in the next three), the first's share of the two in the broad channel, the broad-leaved share and the
trunk space their weighted means (the floor's litters split by that share, no longer whole); the shader blends the two kinds' looks,
skies and direct light by the share (`code_a`, `code_b`), the law's crown stretch and the shrubs' gates read the first. The shrubs'
low/tall codes still take the first node holding a shrub stand (registered).
CORRECTED (the same night, the texels' reasons, `VD_DEBUG_PLANTS_NONE=1`, `client-v22-b372d`, the 5 km still): the painted stills'
teal blocks are NOT missing forest — at rung 9 the texels the law names no plants for stand ~7 450 m down with every row held: the
SEA's floor (the law refuses the sea's nodes); at rungs 14–18 the horizon past the row square. THE STAIR-STEPS ARE TRANSIENT: absent
from every still taken once the ground is whole (3 and 5 km, `two_kinds_3km.jpg`, `two_kinds_5km.jpg`), so in the descent they are
pieces drawn before their 16 m tiles land (the 128 m look, the forest 0.08 thinner by the fold reading, its fine plants word absent)
and drawn again when the tiles come — a loading pop, the fold's bias its size. The two kinds' cure stands on its own law (a node's
kind no longer steps at the lattice) but removed no visible edge at these poses and changed the forest's look (the litter split by
the share: fewer orange sunlit gaps, a smoother grey-green) — the owner's look owed before it stays.
★ B371 BUILT AND MEASURED (2026-12-09, `client-v22-b373`): THE 128 m LEVEL'S OWN RUN-ON (`ecotone::point_ground`: a place on the
128 m tiles reads that tile's run-on plane, its area in 16 m cells, the place's own rain where the plane cannot be made;
`VD_BENCH_COARSE_RUNON=0` the control; `VD_BENCH_CANOPY_COARSE=1` the bench's canopy on the 128 m level alone). THE PAIRS (16 m as
drawn | the 128 m level before | with its run-on; `coarse_runon_3km.jpg`, `coarse_runon_stand.jpg`): the drawn picture's mean
difference from the 16 m look 0.90 → 0.95 levels at 3 km and 0.84 → 1.16 at the glacier stand (the near slopes 0.71 → 1.05); the
trees' green share 0.002–0.003 and 0.013–0.014 in all three; the frame 58.6 → 59.6 ms (the logins' spread) — the canopy's share
moves to the 16 m fold (RMS 0.117 → 0.051) but the drawn picture does not move toward the 16 m look: the coarser level's look
differs from the finer's by about one display level either way (the 16 m level adds its soil law's pale outcrops). The owner's look
owed: keep or turn off.
THE FAR SQUARES (B371's "design and price it"; the stills at 150, 60 and 20 km on the descent's line, poses 1996–1998): the SNOW's
outline is smooth at every height (the height-plane premise refuted: the snow line is not drawn on flat facets); the squares are
ROCK-COLOURED HALOS round the snow and a few lone squares, 15–20 px (1.5–2 km) at 150 km, rounder lobes at 60 km, smooth contours at
20 km — so they scale with the drawn rung's texels and stand only past ~100 km. NOT the haze cut (bit 256 off: unchanged), NOT the
second scale (bit 32 off: unchanged), NOT the cover's kinds (bit 524288: the halos unpainted grey); they vanish with no ground library
(the untextured paint). NEXT: each material word painted at 150 km to find the one that switches texel by texel, then the cure and
its price. ALSO SEEN at 20 km: large dark straight-edged shapes over the forested slopes (cause not yet read).
THE FILMS AGAIN WITH B371's FIXES (2026-12-09, the owner: "Film the same clips with the fixes please. But in the end camera should be
directed not to the ground, but to horizon, as if it stands on the ground"; `client-v22-b373`, the live fine solves held). THE PILOT'S
NEW PARTS (scratch `measure_f.py`): `--level from:to` carries the view's pitch from its elevation when the eye passes `from` (the
target's distance, or the height when gliding) to the horizon at `to`, even in the logarithm of the distance (the braking approach is
exponential), fed forward as looks (the look's pitch turns the view about its own level right axis one for one); `--turn deg:secs:wait`
turns the view's azimuth level on the ground, each step read in the frame the look integrates in (the start pose's up and right),
after the ground is whole (`wait` < 0); the record plan's segments end on a still eye (`still`) or a whole ground (`pend`). THE DESCENT
(desc6): the old target stood 62 m over the ground — now on it (2.5 m over the field the client held); the view levelled −60° → 0.01°
over the last 2.4 km. ★ FOUND: (1) THE STAND'S GROUND LOADS FOR MINUTES AFTER A DESCENT — 4 259 pieces pending at the touchdown, 1 906
a minute later (a fresh login at the same pose: 410–425 s to whole); meanwhile the picture is BROKEN (`stripes/b373/desc6_standing.jpg`):
a pale mirror over the lower half (trunks hanging from a shoreline, the hills upside down), grass over the horizon — the eye under the
coarser stand-in on the 40° slope (the still at the same pose once whole: a sunlit forest floor, the same with no water drawn,
`stand_lvl_dry.jpg`; the eye 4.1 m over the whole ground, 2.5 m over the field held while loading). F9's rule broken (the next rung
stands whole meanwhile — here it stands over the eye). (2) Both stands face their own uphill slopes: level, the hillside fills the
view — hence the turn. THE GLIDE (glide6, landing on its own): met a 40° upslope at 60 m/s (126 m to 1 m in ~4 s; the stamp's height
read every ~0.6 s — the client at 650 ms a frame under the capture and ten conversion jobs; now three, low priority: ~3.2 frames a
second). glide7: a straight braking approach from the glide's start to glide6's touchdown (8.65 km at 11.4°, along the view's 12°,
`min(60, √(2·1.5·d), d/5)`), levelled from 400 m out; touchdown 170 s; the eye 5.2 m over the WHOLE ground (the loading field 3.6 m
higher); whole 77 s after the touchdown; the turn; the end looks down the valley to the mountains (`glide7_last.jpg`). SEEN: the
loading time-lapse faces a trunk half a metre off; on the far mountain a FLAT, LIGHTER GREEN BAND over the textured forest — the
handover from the drawn trees to the far canopy term, a tone step (`glide7_last.jpg`, `glide7_sheet.jpg`). Clips:
`stripes/b373/glide_slow_descent_landing.mp4` (73 s: the flight 4×, the loading 8×, the turn 2×, 10 s standing).
THE DESCENT AGAIN (desc7, the same pilot with the turn after the ground is whole): touchdown 244 s after the start; THE STAND'S GROUND
WHOLE ~200 s LATER (the loading's 1 fps time-lapse: the broken mirror view, then the ground arriving dark, then sunlit); the turn began
— and the memory watchdog stopped the session 28° in (swap 14.0 GB; the stills' second session at this stand, 30 m up, stopped the
same way: ★ THE CLIENT'S MEMORY AT THIS FOREST STAND IS THE CAPTURE'S LIMIT ON THIS MAC). The turn and the hold filmed in a second
session spawned at desc7's last eye and view (pose 1984; the spawn sets the eye 1.6 m higher, 4.2 m over the same ground), crossfaded
at 68 s. The end looks out of the forest to the valley and a snowy peak (`desc7_last.jpg`). The descent still shows THE STAIR-STEPPED
TILE PATCHES at 1–3 km (the canopy where the 16 m tiles have landed; the transient loading pop measured above). THE STILL HOLDS
SCANNED (the same local flicker scan, only the frames after each turn): the descent's stand 0 of 95 frames flagged (max 1.7 levels,
the noise); the glide's stand flags only a thick fir branch and needles half a metre from the eye swaying in the wind (frames ~0.25 s
apart) — motion, no render flicker. Clip: `stripes/b373/descent_orbit_to_stand_horizon_s.mp4` (94 s). OPEN (the owner's word): the
eye under the coarser stand-in while a stand's fine ground loads (finding 1 above), and the far canopy's tone band.
THE GROUND'S COLOUR BY DISTANCE (2026-12-09, the owner on the descent: "on the high orbit the colours of the ground are different,
then on closer look, and when we come closer it's even more different, as soil has different Color … find the generic cure, that works
for the whole game"). MEASURED: the mean of one ground footprint round the stand (the descent flies along its view, so the stand stays
at the centre; scratch `footprint_colour.py`). IN THE FILM (1 km footprint): 305 → 8 km a gradual grey-blue → darker green (the air
thinning); at 6.3 km a JUMP to pale neutral grey (Y +58 %), the frames 6.3–2.1 km all LOADING (952–2 365 pieces pending). STILLS WITH
THE GROUND WHOLE, NO AIR, FIXED EXPOSURE (`VD_SKY=0 VD_EYE_ADAPT=0`, poses 1985–1989, 1999 on the descent's line): 1.15 km (81,85,65)
Y 0.087 = 2.1 km (79,85,64) 0.086; 7.2 km 0.073; 23 km 0.072; 69 km (82,86,71) 0.089; 173 km (89,90,78) 0.100 — the open ground ochre
soil from 23 km in, PALE GREY ROCK from 69 km out (`same_ground_by_distance_noair.jpg`). THE LOADING STAND-IN at 2.1 km against the same
pose whole (`standin_vs_whole_2km.jpg`): (117,113,108) Y 0.166 against (101,107,96) 0.141 — the forest absent but for the tiles whose
trees were built, the floor rock-grey. ★ ONE ROOT, TWO LAWS FOR ONE THING (read in the code): the bare share is the 16 m steady-soil law
(`terrain::soil`, Oregon's P₀ 268 m/Myr, per cell) ONLY where the client holds the 16 m tile (B362, `ecotone::one_soil`, `Field::placed`
→ None without the 16 m book); everywhere else — a place whose 16 m tile has not landed, far pieces, the server's far shares from rung
13 (`terrain::far_shares`, the node law only) — the 8 km node's step (Tennessee's P₀ 77 m/Myr, E/P₀ ≥ 2 → all rock), which reads every
node of these glacier valleys as rock; no fold of the 16 m law reaches a coarser level (the server's advance holds the 128 m level only;
the 16 m law run on 128 m heights finds ~0 % bare, B228/B229). AND inside ~7 km the ground draws no canopy term (the trees supply the
crowns), so where a trees' tile is not yet built nothing stands in. B227 broken twice. The air's blue veil from orbit is the air's law
(kept). OPEN: the cure's design and price for the owner.
★ B372 IN PROGRESS (2026-12-09). (A) "CANOPY STANDS IN": the crowns' table marks every made near tile within the ring's span (one with
its crowns' raster, two without — with the far pictures no near tile keeps one, `try_trees::crown_table_bytes`); the ground's term
draws whole where a place's trees are not built (`ladder_fade.wesl` `near_tile_built`: within the near tiles' reach where its near tile
is not built and no far picture draws it — a far tile's pictures only past the near ring's band's start — and within the pictures' reach
where its far tile is not held). The first loading A/B (from 23 km to the stand, `client-v22-b373` | `b374`, `standin_ab_sheet.jpg`):
the pale unbuilt patch at 3.5 km covered by the term; the 1.8 km FLAT-BROWN STEPS in both — not the detail atlas (no piece refused a
slot: peak 4 071 of 6 144, `refused` 0 in every run), read next with the canopy word painted in the same flight. (B) "FOLD BY LAW": the
soil bench (`examples/soil_bench`, today's FINE_VERSION 22 ground; `at:x,y,z` names a stand by a point, `--where` prints the stands'
eyes) — at the descent's glacier stand (node 4584179, its 9 16 m tiles) THE 16 m LAW'S HILLSLOPE BARE SHARE IS 1.63 % (0.26 % past S_c;
the river's ground 0.6 %) against the node's step's 100 %; the eight earlier stands hold no 16 m tile since the world move — solved now
by a view's want (poses 1960–1967, live fine solves), then the fold measured across them.
B372 (B) MEASURED ON SIX STANDS (2026-12-09; the eight earlier stands visited with the live fine solves and a five-minute dwell — the
first visits, cut ~10 s after the ground was whole, stored no 16 m tile; three stands still none: 5121968, 4862131, 3297085): THE 16 m
SOIL LAW FINDS ALMOST NO BARE ROCK ON TODAY'S GROUND — 0.00 % of the hillslope at 4731088, 168007, 1272 and 8791739 (the folded-belt
and basement peaks), 0.25 % at 22095, 1.63 % at the glacier stand; mean 0.35 % over 179 747 paired 128 m cells; the best closure
(province × S) left-one-stand-out R² 0.04, the far pixel within one level at 98 % of 45 nodes — a fold of almost nothing. THE CAUSE
READ: one physics at two scales with two calibrations — the steady soil `h = h₀·ln(ρr·P₀/(ρs·D))` with the creep's divergence `D`; on a
steady hillslope `D` equals the place's lowering rate, and the hilltop's curvature that carries it is `E/κ` (Hurst et al. 2012: at
0.5 mm/yr over κ 0.003 m²/yr, 0.17 1/m — a crest a few metres across), under a 16 m cell, so the 16 m law reads `D` far too small (since
B276's creep no cell passes S_c either); the node's step uses the identity itself (`E/P₀ ≥ 2`) with Tennessee's P₀ 77 m/Myr against the
16 m law's Oregon 268 (B227 Q1: ONE calibration body, Oregon). Folding today's 16 m law would draw every mountain as soil at every
distance. The owner's word owed on the law before the fold is built.
B373 BENCHED (2026-12-09, `soil_bench`'s rate law: the node's `rise_of` U bilinear in `ln U` at each 16 m cell, bare past Oregon's P₀
in rock units — L1 alone, L2 save the hollows `−∇²z < 0`; `rate16_N.png`): THE GLACIER STAND (the descent's) — its nine nodes' U
0.48–2.89 mm/yr — L1 100 %, L2 53.5 % of the hillslope bare, the node's step today 100 %, the 16 m soil law 1.6 %; 168007 (two nodes at
1.46 and 0.25 mm/yr) L1 2.1 %, L2 1.0 %, the node's step 23.7 %; 22095 (U 0.10–0.18 mm/yr) L1 0 %, the node's step 66.6 % (Tennessee's
line 0.154); 4731088, 1272, 8791739 (U ≤ 0.05 mm/yr) 0 % everywhere. THE RATE LAW TURNS THE FORESTED GLACIER VALLEY TO ROCK (L1) or a
16 m salt-and-pepper of rock and soil (L2: the 16 m curvature's sign flips cell to cell — no coherent outcrop). READ: one Oregon P₀
cannot hold fast-eroding wet mountains — soil production rises with warmth and rain (Larsen et al. 2014, Science 343: Southern Alps
soils produced at up to ~2.5 mm/yr; Taiwan's and New Zealand's fast mountains are soil- and forest-mantled); the owner's word before
renders.
B374 RESEARCHED AND BENCHED (2026-12-09). THE LAW (read at source by an agent; `docs` notes in its report): Norton, Molnar &
Schlunegger 2014 (Geomorphology 204:510, eq. 7) — `P₀ = a₀·P·exp(−Ea/R·(1/T − 1/T₀))`, Ea 77 kJ/mol (Velbel 1993, White & Blum 1995) —
re-referenced at the Oregon Coast Range (268 m/Myr at ~1 700 mm/yr and 282.15 K: Anderson et al. 2002's CB1 1.6–1.8 m/yr, ~9 °C); checks
San Gabriel 159 against 170 m/Myr, the Southern Alps 920–1 250 against 1 700–3 200 (a factor 2–4 scatter stated). EEMT (Pelletier &
Rasmussen 2009) refuted for other bodies (a Gaussian of Earth's climates); Dixon & von Blanckenburg 2012 a speed limit, not a law.
THE STANDS (each node's rain and air from the rows): P₀ 30–163 m/Myr (this body cooler and drier than Oregon); the glacier stand
(−6.6 to 8.4 °C, 503–1 311 mm) P₀ 30–74, its nodes' E/P₀ 8–61; 22095 1.1–1.9; the four slow stands 0.01–0.4 (soil). BY THE LAWS THE
GLACIER VALLEY IS A COLD, FAST-ERODING MOUNTAIN — MOSTLY ROCK; its forest (the canopy law) stands on it today. THE MISSING LAW (Larsen
et al. 2014: below the tree line hillslopes stay soil-mantled where erosion passes production, landslides carrying the excess): the bare
share rising gradually with `E/P₀` — DiBiase et al. 2012 (ESPL 37:855) to be read at source; then maps and renders.
B375 BENCH BUILT AND RENDERED (2026-12-09, `client-v22-b376`, `VD_BENCH_ROCK_LANDSLIDE=1`, client only): each node's bare share
`1 − exp(−k·max(0, E/P₀ − 1))` (`vd_client::substance::landslide_bare`: `E` the node's `rise_of` U, `P₀` by Norton et al. 2014's form at
the Oregon Coast Range, `k = (ρs/ρr)·h_c/d` with h_c 0.1 m, d 0.7 m; the threshold slope bare whole; ice, salt, regolith their own) in the
material texels' node draws (the cover the soil its weathering names), placed over the 16 m cells by the soil's potential (B362's one
soil off under the switch: the rank placement, `node_threshold`), the canopy plane's crowns only on what it leaves. RENDERS on the
descent's line (`slide_2km.jpg`, `slide_173.jpg`): from 2.1 km today's forested slope becomes a ROCKY MOUNTAINSIDE — rock on the ridges
and convex ground, soil and scattered trees in the hollows, the patches following the ground (blotchy in places); the 1 km footprint's
Y 0.141 → 0.138, green → grey-brown; from 173 km nearly unchanged (the canopy term covers the floor). THE STAND under the switch and the
23 km still stopped by the memory watchdog (swap 14 GB; the switch's canopy planes read each neighbour node's rank — a cost to cure
before any default). The owner's look owed.
★ B376 BUILT (2026-12-09): THE GENERATOR'S NODE LAW (`vd_terrain::substance::node`, both hosts) — wet, not at the threshold slope:
the province's rock over the share `landslide_bare_share(U, soil_production_m_yr(rain, T))` and the soil its weathering names on the rest
(`rock_over_soil`; the weathered face and the `PATCHY_END` step retired from the drawing; `soil_depth_m` unchanged, its Tennessee P₀ a
registered inconsistency); `FAR_SHARES_VERSION` 5 (the shard refolds at its start); tests `the_soil_production_by_climate_and_the_landslides
_share` and the node test's weathered-face case rewritten (substance 49, far_shares 4 passed). THE CLIENT (`client-v22-b377`):
`vd_client::substance::landslide_on` the default (`VD_BENCH_ROCK_LANDSLIDE=0` the control: B362's one soil) — the node law's share
placed over the 16 m cells by the soil's potential (`node_threshold`'s rank), the canopy plane's crowns on what it leaves (the nodes'
thresholds blended by their weights per cell); client substance 12 and ecotone 5 tests passed. OPEN: the memory at the stand (measured
next), the patches' smoothing, the renders by distance (the no-air ladder again: one colour at every distance), then B373's completeness.
B376 RENDERED BY DISTANCE (2026-12-09; the no-air ladder on the descent's line, the 1 km footprint, Y): today (b373) 1.15 km 0.087,
2.1 km 0.083, 7.2 km 0.073, 23 km 0.072, 69 km 0.089, 173 km 0.100 (ochre-green near, grey far); B376 on `client-v22-b377` 0.115, 0.113,
0.112, 0.105 near — ONE COLOUR FROM 1 TO 23 km (96–99, 91–96, 77–82) — but 0.084, 0.091 far (the coarse levels' crowns whole: the far
canopy dark); `b378` (the coarse crowns `c·(1 − bare)`) 0.134, 0.128 far — 12–17 % brighter than near (the fine level's rock on the
convex cells and the crowns in the wet hollows: the crowns and the rock anti-correlated); `b379`: the coarse crowns the lesser of `c` and
the soil's share (the rock's rain shed onto the soil about it, as the 16 m run-on counts it), rendered next. At 23 km in the normal look
(`slide_23km.jpg`) the forest haze with rust bands round the snow (the node step's rock halos) becomes a grey-brown rocky range, the halos
gone. THE STAND'S MEMORY: the client 24–27 GB and the planet's shard 14 GB at the stand looking out — the same under the control
(`VD_BENCH_ROCK_LANDSLIDE=0`), so not the new law; the stand sits at this Mac's edge (registered; no earlier baseline of the shard's 14 GB).
A field keeps no neighbour node's rank since `b378` (memory unchanged by it).
★ B376's LADDER CLOSED (2026-12-09, `client-v22-b379`: the coarse crowns the lesser of `c` and the soil's share): THE SAME GROUND READS
ONE COLOUR AT EVERY DISTANCE — Y 0.116 (173 km), 0.116 (69), 0.105 (23), 0.112 (7.2), 0.113 (2.1), 0.115 (1.15), colour (96–100, 91–96,
77–83): within ±5 % (today ±16 % with a hue flip); `same_ground_by_distance_old_new.jpg`. STILL OPEN: the far texels' squares at 69–173 km
(B371's far squares), the patches' smoothing, the stand's memory edge, the descent filmed again, B373's completeness rule; nothing
committed.
THE FILMS WITH B372–B376 (2026-12-09, the owner: "Films?"; `client-v22-b379`): `stripes/b373/glide_rock_law.mp4` (75 s; the glide's
approach, touchdown, the loading's time-lapse, the turn to the valley — the ranges rock with forest in the valleys; the near rock and soil
patches blotchy) and `descent_rock_law.mp4` (87 s; desc8 stopped by the memory guard 70 s into the stand's loading, the turn filmed in a
second session at its last eye — pose 1978 — under an 18 GB swap ceiling, `MEM_WATCH_SWAP_MB`, the disk floor kept; swap peaked 14.1 GB;
crossfaded at 61 s). The loading's stair-steps at ~2 km and the stand's brief mirror view remain (B373's completeness rule, not built).
★ B373's LOADING FIXES BUILT (2026-12-09, the owner: "Build fixes for descent loading problems"; `client-v22-b380`). (1) AN INCOMPLETE
PIECE NEVER REPLACES A COMPLETE ONE: `ChunkGeometry::coarse_ground` (its own ground on the 128 m view — the detail map's coarser start no
longer counts) and `incomplete() = rough | coarse_ground`; at the harvest a wanted, incomplete piece over a COMPLETE drawn cover
(`arrival::covering_column`, `cover_complete`, `holds_back`) lands hidden in `Terrain::held_back` (its relief base and detail slot kept
aside) — never a piece already visible, never in the eye's own column while the eye is low, never before the ground is ready (the login
as B86 item 7); the release hold and the stand-ins' cover switch read a held piece as not arrived, `open_quarters` opens the cover's
quarter over it, `show_or_hide`/`want_caster` keep it hidden, `recheck_held` shows it again when its cover goes; its complete rebuild
ramps up from the cover. (2) THE EYE FIRST: `stand_in::eye_priority` (below every other priority, coarse-first) for the eye's and the
lead's columns at every rung (`ladder_view::eye_first_columns`, the 8 neighbours at rungs 0–1); the eye-quarter guard — a cover's quarter
over a low eye (under `dropped_bound_m(L) + cell_m(L)`) not held at its own height. Tests: arrival 14, stand_in 6, ladder_view 44,
client-render 63 passed; chunks 64 passed, `the_sheet_stands_on_the_grounds_own_triangles_and_cuts_only_the_deep_floor` failing (the sea
sheet's glint variance, untouched code — stale since B348–B349, unconfirmed at HEAD); clippy clean. Judged next by the descent from 23 km,
before (`b379`) and after.
B373's LOADING FIXES JUDGED (2026-12-09): THE LANDING CURED (`stripes/b373/landing_before_after.jpg`: the first loading frame at the
stand — before the eye stood under the 128 m ground on the steep slope and looked from inside it, after the eye's own ground first and
the cover over it sunk: the real ground from the first frame). THE STAIR-STEPS NOT CURED BY THE HOLD (desc9: `held_total 0` all flight —
no piece was rough or on the coarse ground; the hold stays a guard). THEIR CAUSE MEASURED (three descents, `client-v22-b380d/e`,
`VD_DEBUG_PLANTS_NONE`'s `PIECE`/`FINE_WORD`/`CANOPY_SRC` lines; a still spawn shows nothing — the login's screen hides its loading):
the canopy term off (`VD_CANOPY_TERM=0`) the steps vanish; the pieces' words never change on a rebuild; THE CANOPY COVER DEPENDS ON THE
DATA A PIECE READ — over the stand's 6.6 km square rungs 6–8 read the 16 m plane and the 128 m run-on (crowns 0.51–0.63), rungs 9–13
the 128 m FAR COPIES' heights alone (no run-on, no topsoil: 0.30–0.38); every first build of the descent: plane 0.456, run-on 0.588,
far copies 0.317, rows 0.212. In the descent the coarse rungs stand in (beige: half the forest) until the finer ones land (grey); past
the 128 m tiles' ask edge it is PERMANENT, hidden within 18 km by the far trees' rasters once they come. B227's defect (every rung the
same view): the cure is a fold of the run-on law where the 128 m tiles are not held — the owner's word owed.
B377 THE RUN-ON FOLD (2026-12-09, the owner: "Server folds the run-on"; `docs/investigation/2026-12-09/runon_fold_design.md`): the
topsoil's capacity MEASURED to change no crowns (the run-on alone crosses); PHASE A BUILT — `vd_terrain::fine::runon` (`runon_cells`
moved from the client bit for bit, 28 rasters compared; `fold_levels`, eight classes by ⌊log₂ A⌋; 7 tests), the client's run-on plane on
it; THE FOLD'S ACCURACY MEASURED (`client-v22-b380g`): the law over a level-2 cell's classes against the run-on law at the same places,
ratio 0.999–1.003 at rungs 6–16, per piece p90 0.005. NEXT phase B (the records' new forms, the shard's fold at each tile's finish, the
advance's re-solve of old forms, the client's far reading, wire minor 47), then the re-solve and the descent's renders.
B377 PHASE B BUILT (2026-12-10, `client-v22-b381`): the records' forms 7 (finished, rivers and fold) and 8 (range with the fold: the far
copies), the fold's eight Rice-coded class planes per level 2–5; the shard's fold at each 128 m tile's finish over the square and a
64-cell ring of the neighbours' FINISHED ground (`finish::finished_planes_ring`, the client's own window; a test); the advance counts a
stored record owing the fold as not done (no new fine version: the heights byte for byte, the 16 m tiles kept); the client's book keeps
the fold per level, `point_ground`'s far reading the law over the classes read bilinearly between the four cells (no cell edge, B233);
`PROTO_MINOR`/floor 47; the disk cache re-asks an old-form far record. SIZE MEASURED (64 real tiles from the disk cache): far copies
28.7 → 94.3 KB a tile (level 2 42 KB of it), the whole record +17.9 %, the planet's store +3.5 GB (21 GB free). Tests: vd-terrain fine
110, the client's 17, wire 11, gateway 16, disk cache 7; clippy clean. THE RE-SOLVE STARTED (`front_renders/advance_b377.sh`: the
advance on all 10 cores, the far planets held, a headless keep-alive).
B378 (2026-12-10, "Region first"): the planet's re-solve MEASURED ~two days (the first 20 min ~10 s a tile a thread, then 26–38 s at the
mountains; 1 033 tiles in 30 min, then 120 in 10) — stopped; the advance's region run control built (`fine_source::advance_region`:
`VD_ADVANCE_AT=x,y,z`, `VD_ADVANCE_RADIUS_KM`), the tiles within 600 km of the descent's stand first, then the descent filmed.
THE DESCENT'S STAIR-STEPS CURED (2026-12-10, `client-v22-b382`): with the fold in (desc10: unchanged) the blocks' cause was sought by
switches and paints on the moving descent (a still spawn hides them under the login's screen): the far pictures off — unchanged; the
term's mean alone (`VD_CROWN_PATTERN=0`, no far tile read) — unchanged; the probe (each pixel's rung) — the whole 6.3 km view one rung
(7); THE BENCH'S PAINT (`VD_DEBUG_CANOPY_TERM=1`, the CANOPY_DEBUG define painting the shade in `detail_shade`) of the crown kinds — THE
STEPS ARE THE KIND CODE'S EDGES: `canopy_word` read the code at the NEAREST material texel (rung 7: ~500 m) while the cover and the
share were filtered, so the term's look jumped along the texels' lines (B233). CURE: `canopy_kinds` reads the four texels (the fine
word's four columns where written) the filter reads, each code's bilinear weight and own share; the term drawn for the heavier code
and, where a second holds weight, for it too, mixed by the weights (`mix_canopy_light`; one evaluation off the edges; a shrub's code
beside a tree's by the nearest alone). `stripes/b373/kindblend_pairs.jpg`: the staircase gone, the kinds' own outline soft. The fold
(B377) stands for the coarse rungs (seen from ~20 km: half the forest before).
B373's LANDING NOT YET ROBUST (2026-12-10): of five descents with the eye-first fix (lfx_after, desc9, desc10, landprobe on `b380`–`b382`)
four landed at 2.5–2.7 m over the drawn ground; desc11 (`b382`) did not — 8 s before touchdown the drawn ground under the eye rose ~19 m
(alt 15.5 → −14.2 as the eye came down 11 m), the eye stood 14.2 m under it for the 40 s recorded while the loading ran on (pending
3 869 → 2 034, built +2 000, no tile missing, no hold, no refusal; two ordinary band releases of ~80 pieces as the band shrank), so the
turn never ran. Every descent lands with ~4 700 pieces pending; whether the eye's own column is built before the touchdown decides it. The
eye-quarter guard sinks a cover over a low eye by its band sink only, less than the most a coarse surface can stand over the finest
(16.7 m here). OPEN: the cause of the rise and why the eye's column waited 40 s (repeated landings with the probe, ~15 min each).
B379 BUILT (2026-12-10, "Tabulate + ahead"; `client-v22-b383`, not yet filmed): (1) THE CASCADE KEYED BY ITS FROZEN SEASONS (the deep share
reads the air only through which seasons freeze: `ecotone::frozen_key`, the same values) and THE LAW TABULATED — each node's
`LawTable` over a plane holds Walter's split and Cai's limits at the law's own air (0.25 K) and water (5 % ln) buckets the cells reach,
read in the law's own order and weights, at each cell's own topsoil bucket (never read between: MEASURED, the capacity read linearly
between every 2nd–8th 2 mm bucket missed the crowns by 0.07–0.13 at single thin-soil cells of the steep tiles); the herbs' floor and the
shrubs' woody share read at the cell after the blend, as the law reads them. `examples/canopy_table_bench.rs` on eight stored 16 m tiles
(forest, shrub tundra, two savannas, three alpine 1.2–4 km relief, a mountain forest): EVERY PART AND EVERY SCALE EQUAL TO THE LAW AT
EVERY CELL (0 difference: cells, 2 × 2 and 16 × 16 means); a plane 0.36–2.71 s (HEAD's cascade key) → 0.35–1.56 s (the frozen seasons'
key) → 0.11–0.83 s (the table), the eight 10.1 → 2.7 s on one core. `VD_CANOPY_TABLE=0` the law at every cell. (2) THE PLANES BUILT AHEAD
(`vd_client::canopy_ahead`): two builders (`VD_CANOPY_AHEAD_THREADS`, `VD_CANOPY_AHEAD=0` none) under the terrain builders (the solves'
class, `thread_class`), each landed 16 m tile queued once (the lane states each realm's newest ground), the pieces' asks first, then the
landed tile nearest the drawn eye; while they run a piece's build never makes nor waits for a plane — it reads the plane kept (an older
one too) and, where none is made, the 128 m level's law at the place, names the planes it waits for (`MaterialMap::canopy_wait` →
`ChunkGeometry::canopy_wait`), and the lane builds it again once they are made (`ecotone::planes_ready`; a plane made asks the walk again;
the detail map kept is built again then). Never the login's screen, never an incomplete piece. Tests: ecotone 10, canopy_ahead 3, the
lane's wait 1, chunks 65 of 66 (the sea sheet's Cox–Munk test fails, outside this change). OWED: the film of the same descent.
B379 JUDGED ON THE DESCENT (2026-12-10, `client-v22-b383`, desc12 against desc11): a piece below 2 km 84–89 ms against 537–1 355 ms;
pending 381 / 1 001 / 2 098 / 3 315 / 3 054 at 15 km / 6 km / 2 km / 300 m / 30 m against 553 / 1 858 / 3 117 / 4 608 / 4 789; the
landing at 2.4 m, the turn ~70 s sooner (433 s against ~500 s). `stripes/b373/descent_planes_ahead_s.mp4`, `planes_ahead_pairs_l.jpg`:
the 600 m patches gone; at 2 km coarse pieces still stand (~3 000 pending at the touchdown: the five builders' throughput, the next
levers the speed-aware asking — B86 item 4 — and the builders' share); at 150 m fewer pale rock patches than desc11 (pieces read before
their planes land take the 128 m reading, then are built again — to be checked settled).
B380 SPEED-AWARE LOADING JUDGED (2026-12-10): built (`client-v22-b384`: `vd_client::speed_lead`, the eye ahead E′ = the drawn eye + its
heading × its speed × the lane's measured land latency, bounded at the drawn ground; `LadderView::wanted_ahead`; the passing pieces under a
drawn cover left unasked, their pending builds withdrawn; the eye's own columns asked whatever). FIRST FLIGHT (desc13, the eye ahead's own
pieces asked beside the eye now's): WORSE — pending 3 649 at 2 km against 2 098 (the latency, 26–50 s, carried E′ to the landing place).
SECOND (`b384b`/`b384c`, `LadderView::ask_ahead` false by default — the eye ahead PRUNES ONLY; `VD_SPEED_AHEAD_ASK=1` the union): desc14
pending 299/591/1 985/2 964/2 627/2 512 and desc15 299/718/1 282/3 716/3 166/3 183 at 15 km/6 km/2 km/600 m/300 m/30 m against desc12's
381/1 001/2 098/3 248/3 315/3 054 (runs vary by ±25 %); THE GROUND WHOLE AFTER THE TOUCHDOWN in 25 s and 39 s against desc12's ~97 s;
2 214–3 451 asks for passed places never built; the landings clean (2.5 m). The pilot's turn waits for no urgent piece and ≤ 32 jobs (the
idle thinning, B127, keeps a few in flight once the ground is whole). `stripes/b373/descent_speed_aware.mp4`.
B381 THE SOLVE'S BYTE-KEEPING CUTS (2026-12-10, `world_solve_speed.md` §8): every digest HEAD's (`l1_speed`: six stands, 53 land
tiles; the new `l2_speed`: nine 16 m tiles); a 128 m land tile −16 % on ten tiles at once (631 → 533 s), one tile 2.3–2.5× on ten
threads of its own; the 16 m solve the same (125 s); the tree's one-thread flood at the first pit restored (it had cost the 16 m solve
13.5 %). No world change, no fine version. NEXT the rounds' convergence (a world change: side views for the owner's look).
B382 THE RUNGS' BLENDING IN TIME (2026-12-11/12, `docs/investigation/2026-12-11/rung_blend.md`): the materials' ramp (`VD_WORDS_RAMP=1`)
measured at the descent's 2 km and 63 m stops — no seen pop was a material switch; the pops were a piece drawn in plain paint on the
coarser ground rebuilt in one frame and trees appearing with their batch. "Let's try": BOTH CURES BUILT BEHIND SWITCHES (§7) — a rebuilt
piece rises from its old build's surface and fades from its old light and paint (`VD_REBUILD_RAMP=1`), the objects fade in with the canopy
term giving way (`VD_OBJECT_FADE=1`); being judged by three runs a side at the 2 km stop (`wr_chain4.sh`). The words' ramp stays off.
B383–B384 THE DESCENT'S STEPS AND THE PLAIN STAND-IN (2026-12-12, `docs/investigation/2026-12-12/loading_stand_in.md`): the bare,
stepped first-visit descent is FINISHED pieces drawing the vegetation's stand-in without its far tile (a flat mean), square by plant
tile; the stand-in's tone where its far tile is held matches the finished look (1.01 at the 2 km stop); building the far tiles first was
worse near the ground (reverted). The rebuild ramp never acted in the descents (no piece rebuilt from its own coarser ground).
B385–B389 THE PLANTS COMPUTED BY THE SHARD (2026-12-12, `docs/investigation/2026-12-12/stateless_plants_design.md` rev 4, three
reviews): the owner's bar "we don't see any tiles loading at all"; RULED — the planet's shard computes the plants' fields and the
plants (trees, shrubs) per finished 16 m tile, stored as their own fine form, sent by distance ahead of the eye (B86 item 6 taken on),
the client only draws (B386); grass and rocks cross as the shard's field, the client drawing them by the same fenced code (B387, B389);
the plants' laws under the generator's fence, every decision in integers (B388). P0, THE BENCH, running (`examples/plants_p0.rs`:
today's placement over whole 16 m tiles — the cost, the counts, the records' and the fields' coded sizes).
B390 P0's FIRST NUMBERS AND THE SHRUBS' CURE (2026-12-12, the plants' design §7a): a forested 16 m tile 4.36 M trees, 1 385 core-s
today, 17 MB as full records (83 % the facts — RULED computed on both hosts, only which candidates stand crosses, ~2.9 MB); 69 % of
today's placement was the shrubs' pass reading shares of nought in forests — CURED in today's client (`Field::shrubs_nought_in`),
every plant's digest the same on three tiles, the trees' tiles 3.1–4.0× faster.
B391 THE PLANTS BY THE SHARD, END TO END (2026-12-12, the plants' design §9a steps 1–3): the canopy law moved into the generator
(`vd_terrain::plants::field`, byte for byte the client's plane on the stored stands); the law's placement and the plants record
(`plants::trees`, `plants::record`, `plants::facts`: 99.997 % the client's plants, the facts named again exactly); the shard's
`Job::Plants`, `FineForm::Plants`, the tiles' two rings in its reasons; `BulkMsg::PlantsPart` (minor 48); the gateway's cache and
paced serve; the client's receiver and its canopy on a shipped plane — 154 pieces landed in a live session. A record's memory 7.7 →
3.0 GB peak (the points' stands by index), the gateway's pieces part by part (a 4.4 MB piece passed the link's buffer). NEXT: step 4
(the client draws the trees from the standing lists; its own placement retired), then the lead (step 5) and one source (step 6).

B392–B393 THE PLANTS' STEPS 4–6 BEGUN (2026-12-12/13, the plants' design §9a, its dated sections):
- **Step 4.** The client's trees come from the shard's standing lists (median ~12 ms a tile against ~1 s placed).
- **Memory.** The client folds each shipped plane once; the shard makes one record at a time.
- **Step 5.** The gateway states a landing view (2 km over where a descent's straight line meets the ground).
- **Step 6, first part.** Every rung reads the shard's shipped plane levels where its 16 m tile is not held.
- **The descent's low blocks.** Their cause was the trees' supply. The standing trees now cross within 8 km of a view (one call on
  both hosts, `vd_terrain::artifact::trees_within_of_head`). The shard wants records by distance, nearest first. A record runs
  2.2× faster with the same digest (the field read once a point) on four threads.
- **desc26 against desc24.** Every near tree tile from a record; at 600 m trees fill the view where the stand-in stood.
- **NEXT:** the records still unmade when the eye comes, the record's next speed, the far look from 1–2 km, the builders' backlog.

B395 THE PLANTS DESIGN FINISHED, ITEM BY ITEM (2026-12-13; the mountain forms stay a switch):
- **The disk cache.** The plants' pieces are kept by the player's disk cache under the climate record's digest and read back by
  need.
- **The first visit** (`first27`, onto unsolved spruce 80 km from the stand) is bound by the 16 m solve. A tile solves in 46.9 s alone,
  but in the session four made no progress in 9.5 minutes (swap ~10 GB, the lowest priority). So the lead's arrival-time ask is not
  brought; the fast world solve (D-SOLVE-SPEED) comes first.
- **THE ROCKS BY THE SHARD'S FIELD AND ONE SHARED CODE** (`vd_terrain::plants::rocks`, B389): the shard's rock field per 16 m cell
  in the record (`PLANTS_VERSION` 3, piece `0xF1`; 476 KB on a rocky tile). The clasts come from it by the generator's
  `cell_clasts` on both hosts; the client keeps today's law only where no field has come.
- **The fence's breach** in `trees_within_of_head` (`hypot`, `max`) cured.
- **The landing's freezes (B396).** Every film with the rocks read by intensity froze 3–7 s on the GPU at the touchdown. With the rocks
  off: 84–350 ms frames under 300 m. Cured by law with the look kept: every level of the pack's rock meshes by the clast's pixels (the
  third under 8 px, never drawn before), and no rocks batch casting into a cascade whose texel is wider than its largest clast.
  desc37 landed right, its frames under 300 m 123–489 ms (were 1.2–2.0 s), the stand's pairs against desc26 alike.
- **The shrubs' facts cured** (`facts::shrub` charting the law's unit direction: 0 differ on the shrub tiles).
- **The landing from orbit (2026-12-13, the owner: "the landing from the orbit where the full planet is visible, so we also see the
  far rungs").** A film from 20 000 km on desc37's line (its camera, its last 400 km), landing right (+2.1 m). Frames 18–23 ms in orbit,
  41–71 ms from 4 000 km to 40 km (up to 280 pieces pending), 149–213 ms at the touchdown (671 pending at 2 km). Found:
  - **the planet blown white from orbit** — the eye's meter averages the whole view, the black space 83 % of it at the natural night
    sky's 1.7e-4 cd/m²: an adapting luminance ~0.003 cd/m², the planet ~17 stops over (B334's law; the eye adapts to what it looks at);
  - **the far sea in rectangular blocks of two tones** from 4 000 to 1 500 km (a staircase edge, darker deep water against pale: a rung's
    boundary as a colour step, W16), and land blocks of another tone;
  - **a straight-edged step** at a piece's edge beside the eye ~1 s before the touchdown;
  - **the client's footprint 22–24 GB** during the film (10 GB GPU, 9 GB large allocations; swap 13 GB) — THE GAME'S: with no record
    17 GB at the login at 20 000 km, 22 GB by 3 800 km, 26 GB at the touchdown (the cause open);
  - **the far rungs' source** (`examples/fine_census.rs`): every one of the 53 674 land and shallow 128 m tiles is stored under this
    build's word (finished or far copies; the deep sea's 84 950 by design none) — the far look is NOT unsolved tiles. The tiles serve
    rungs 7–12 only (`fine::read`: a rung over 12 is `Outside`, today's read): from ~3 000 km up every piece draws the 8 km rows, never
    the fold of the solved ground (B227: every rung the same view, only coarser); between 4 000 and 1 500 km rung-12 pieces (the tiles)
    stand beside rung-13 pieces (the rows) in two tones of sea; over the deep sea rung 12 is never built (no tile);
  - the clouds were OFF in the film by the capture script (`cap4.sh`'s `VD_CLOUDS=0`, `CAP_CLOUDS=on` keeps them); the glow is the
    window's bloom (on with the sky) over the overexposed planet.
- **The client's memory (2026-12-13, the owner: "Fix all, Go").** `VD_MEM_LOG=1` (`vd_client_render::mem_report`) logs every 10 s
  the images (CPU copies, GPU bytes, by source), the meshes and the artifact book (128 m and 16 m tiles, the plants by part). At the
  orbit login: 233 images, 4.1 GB of CPU copies (the packs' 107 textures kept beside the GPU's) and 9.4 GB on the GPU (the packs'
  textures uncompressed RGBA8, 85 MB a 4K texture with mips; the ground's three 4K × 64-layer arrays 4.1 GB, all layers used).
  - **The packs' textures load for the GPU alone** (`try_trees`' glTF loader, `load_materials` = render world): −4.1 GB.
  - **The packs' textures in BC7** (`surface-import`'s `pack_bc7`: every mip block-compressed, sRGB kept, the leaves' alpha kept;
    decoded back: mean error 0.5–3.1 levels, the worst texel up to 117 on normal maps): `nm/trees/glb7`, `nm/grass/glb5`,
    `nm/rocks/glb2` the defaults (glb6/glb4/glb1 by `VD_TREES`/`VD_GRASS`/`VD_ROCKS`); the images on the GPU 9.4 → 6.3 GB.
  - The footprint at 2 700 km 22 → 13 GB. Left: the artifact book from orbit (9 589 128 m tiles, 752 MB; 426 16 m tiles, 312 MB) and
    THE PLANTS' 42 TILES 1.6 GB (~39 MB a tile — the standing lists' 12-byte entries suspected; split by part next).
- **The eye from orbit by its fixations (2026-12-13).** The meter's law amended (`vd_client::eye_adaptation::fixation_adapting`; the
  shader's three passes in `eye_meter.wesl`): every 1° spot a fixation (Ward Larson, Rushmeier & Piatko 1997 eq. 1), its adapting
  luminance Moon & Spencer's (1945; Ward Larson eq. 8–9: 0.913 its own, 0.087 the field's `cos θ/θ²`-weighted mean — a uniform
  field adapts to itself), the view's the log-average over the spots weighted by where a viewer looks on a screen (Clarke & Tatler
  2014: σ² 0.22, ν 0.45 in half the picture's width). `VD_EYE_FIXATION=0` the whole view's log-average (B334's meter, the control).
  ★ A VIEWER FIXATES ONLY WHAT IS VISIBLE: a spot whose light is under Crumey's large-patch threshold of the glare scattered onto
  it is no fixation (Clarke & Tatler's Gaussian alone read 96 cd/m² from 20 000 km, +5.3 stops). MEASURED (`VD_EYE_LOG=1`): from
  20 000 km 2 940 cd/m², +0.54 stops (the old meter ~+17); at 3 000 km 2 938 against 540 cd/m²; at the stand 1 426 against
  1 212 cd/m² (a quarter stop darker). The pairs sent.
- **The standing lists packed generically** (`vd_client::artifact_book::StandingList`: each field as wide as the list's largest
  value needs, a 32-bit word when the fields fit, else 64-bit — every body's tiles pack): 914 MB for 43 tiles at 3.5 km against
  ~2.7 GB unpacked.
- **The far rungs' design** (`docs/investigation/2026-12-13/far_rungs_fold_design.md`): the far rungs stand on the 8 km world
  (the piece tint at 3 000 km all rough, the tiles serving rungs 7–12 only); the cure the planet's shard's fold of its solved
  ground per node (surface, wet share, the relief's shade, the materials) and the advance's set (a bit a 128 m tile), every body
  by one machinery — ~4–6 MB coded per world version: the SL6 ask.
- **The far ground (B398) built, steps 1–2:**
  - **Record:** every solved node's share, wet floor, level and dry ground, plus the solved tiles. 5.51 MB coded for the home
    planet, built by `examples/far_ground.rs` and kept under the far lakes' row.
  - **Client:** the far rungs' heights and water fold from it; rung 13 stands on the solved nodes; the 128 m book never waits for a
    tile outside the solved set.
  - ★ CORRECTED 2026-12-14: **the record never reached a client** until its crossing was paced (5.5 MB in one tick passed the
    transport's 4 MB retry buffer, B263's limit; the gateway sent it to a session in one beat too). Now paced on both legs
    (`fine_ship::FAR_BYTES_PER_TICK`, the gateway's `lakes_sent` part by part): `far_held` 3 542 912 rows, the 65 rung-12 pieces
    that waited for deep-sea tiles that never come no longer rough. The pairs before were void.
  - **The rectangles' cause, MEASURED** (`VD_DEBUG_PIECE_STATE=2` by rung, `VD_DEBUG_CANOPY_TERM=1`, `VD_CANOPY=0`): all inside
    rung 12, the canopy law's words drawn only inside the client's row square (25 row tiles); past it the far shares' older cover law.
  - **Step 4 for the canopy built** (`vd_terrain::plants::far_canopy`): the canopy law's fold over the solved ground per far cell,
    after the nodes in the same record — 2.73 MB more (the record 8.23 MB against the ruling's ~4–6 MB estimate, the honest size);
    35 min on all cores; a far texel reads it (`vd_client::ecotone::canopy_forms`, one assembly with the near texel's).
  - **The straight lines after step 4 (the owner: "the difference between areas is visible and strait lines")** — the design note
    §10–§11: the dark wedge is the 8 km world's belt triangle at a plate junction (B264, registered; the 1 228 unfolded tiles
    REFUTED as its cause — all deep sea); its cure the junctions' belt law and a world move (the owner: "resolve is ok"). The orange
    stair-steps were LAND TEXELS DRAWN AS TODAY'S PAINT: where the record's outcrop names gravel (till, talus), regolith (ejecta) or
    salt and no bedrock, the five-kind rock composition is empty and the client read that as "no land node" — CURED in the client
    (the land by its weight; the bare share's kind the weathered face, a NAMED INTERIM until the far shares carry the three, an SL6
    ask). Bench switches: `VD_DEBUG_TEXEL_PATH=1` (each texel's words path), `examples/far_shares_at.rs` (the stored far shares and
    far canopy at named nodes).
  - **The far blur and the rungs' seams MEASURED (2026-12-15, the design note §12)** — `examples/far_resolution.rs` (the drawn words'
    data spacing over the pixel at an eye; the 128 m copies a pixel-sharp drawing needs, sized from the store) and
    `examples/rung_words.rs` (each rung's texels against the finer texels' mean): the shade at the pixel at every height; the
    colours and crowns 4–14× the pixel from 400 km up (the 3.875-cell texel and the 8–32 km sources); the seams from rung 11 (the
    bare share p95 27–42/255 at rungs 11–13). The cure (words per geometry cell from the 128 m level's coarse copies) awaits the
    owner's choice of who computes them.
- **NEXT:** the far rungs' steps 3–4; the plants' memory, the far rungs' source (a still at 3 000 km tinted by each piece's ground), the eye's pairs; the near
  ground's remaining frame cost at a landing (trees, grass), the touchdown's last 1.8 s frame.
  - **Option (b) MEASURED (2026-12-15, the owner: "B"; the design note §13)** — `examples/far_words_size.rs` over all 55 358 stored
    128 m tiles and `examples/far_words_fine.rs` on 200 finished ones: the shard's words at each far copy cell (the canopy law's seven
    parts, the bare rock placed by the soil law, the rock by the outcrop rule — §11's gravel, salt and regolith carried) cost 41.9 KB a
    tile at 512 m–4 km against the copies' 91.7 KB, whose run-on classes (63.2 KB, read only by the far canopy reading the words
    replace) leave the crossing: a tile −23 %, the pixel-sharp 3 000 km view 17.5 MB (today's blurred login 19 MB); the store +2.3 GB;
    0.27 s a tile on one core (31 min the planet on ten). The 128 m / 256 m words (471 / 128 KB a tile) are the client's own planes
    made ahead (B379). The rung 8/9 seam p95 crowns 6, grass 10, bare 16 (/255) against today's far seams 27–42. SL6 asked.
  - **B399 BUILT (2026-12-15, "Yes, replace run-on (Recommended)"; the design note §14, DEFERRED D-TERRAIN-26)** — the far words in
    the generator (`plants::far_words`), kept per tile (`examples/far_words.rs`, every stored tile), sent by the shard in place of the
    run-on fold (`WORDS_RANGE_FORM`, wire minor 49), held by the client's book, read by the far forest and drawn per geometry cell at
    rungs 9–14 (crowns and bare rock in the fine plants word). THE PAIRS TAKEN (the design note §15: 3 000 km, 2 500 km, 63 km —
    the valleys' forests and the bare crests per cell where the texels drew a pale wash); rungs 7–8 built (the client's 128 m planes
    ahead; no change seen at 63 km); the far words' bare rock placed inside each node's square CURED by B376's four-node blend (every
    tile's words computed again); the island's pale squares MEASURED as the crowns' kind code a far column read at its nearest
    material texel (broad-leaved beside conifers, 15 km squares) and CURED by B400 — each far column's kind by its own nodes; the
    cube face 3/5 edge's straight line (older than B399) next. Owed: the grass and rock kind per cell, the
    shard's own pass, a lifeless body's words, the all-lake texels' paint (D-TERRAIN-26).
  - **THE DESCENT FILM'S THREE DEFECTS (2026-12-16; the design note §16)** — THE LIGHT WATER CURED (a piece's sea sheet and floor kept
    their landing tag when its quarter opened, so the sea sank ≥ 6 km under the sea-level air while its ground stood; every tag rewrite
    now reaches the riders, `client-v22-rb43`; the pair: gone at every height); THE WAVE at 129–75 km traced to the plants word with
    no fade-out band (the rung-8 ring's gully forests sweeping over rung 9's) and SOFTENED by the band (the words to their two-by-two
    fold across the band, as the normals; `client-v22-rb44`; the pair under held clouds: the ground's sudden detail 58 → 13 tiles,
    by twice 8 → 0; the young ring softer while in its band) — but the owner on the new film (2026-12-17): "1:39-1:45 - the rung
    change still as wave": THE RUNG 8/9 WAVE OPEN (§17, D-TERRAIN-26; four changes measured, none its carrier — B401's far words
    from the finished tiles' 128 m cells kept; the next experiment the carrier by removal); THE CLOUDS' BLINK CURED (a cluster of small cumulus on one recorded
    frame in three, ~2.5 s, steady under a still eye: the cover map re-centred on the foot each eighth of a texel slid its grid
    over the ground — THE MAP NOW STANDS ON THE GROUND, re-centred a quarter-reach on by whole texels; the final form's pairs:
    one-frame clouds 16 → 0 held, 12 → 1 live; the six shadow cascades no longer re-marched at every bake, the saving not
    measured); the live run's one event left (the reach's quarter-octave step) and the wind's drift bakes answered by THE MAP'S
    WIND EPOCH and THE FADE of its changes (on by default, their benefit owed a film); the shadow cascades' own step (a
    lighting step at ~109.5 km) and the crowns' kinds on the node lattice registered (D-TERRAIN-26).
