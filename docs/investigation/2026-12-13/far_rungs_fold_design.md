# The far rungs as the fold of the solved ground (2026-12-13)

The owner on the orbit film: *"What's happening with far rungs? … Why a lot of far rung tiles are not solved at all?"* → *"Fix all,
Go"*. This note states what the far rungs draw today (measured), why it breaks rulings B227 and W16, and the cure, priced. The cure
needs new data from the planet's shard to the client, so it waits on an SL6 answer.

## 1. What was measured

- **Every land and shallow 128 m tile is solved.** `examples/fine_census.rs` on the home planet's store (cluster down): all 53 674
  tiles of the advance's set (land and the sea within 200 m of the level) are stored under this build's word, as finished tiles or
  far copies. The deep sea's 84 950 tiles have none, by design (B217, B269).
- **The 128 m tiles serve rungs 7–12 only** (`fine::read`: a rung over 12 is `FineZ::Outside`, which means today's read, the 8 km rows).
  Rung 12's cells are about 4 km. So from about 3 000 km up, every piece draws the 8 km world.
- **The piece tint** (`VD_DEBUG_PIECE_STATE=1`, a still at 3 000 km on desc37's line) shows every land piece red. That means its
  detail map, its materials and its finer normals stood on the 8 km rows, although the client held 8 743 128 m tiles. Rungs 12–14 were
  drawn, with 65 pieces on the rows.
- **The rectangles.** Rung-12 pieces read the tiles' heights, and with them the solved relief's shading. Rung-13 and rung-14 pieces
  read the smooth rows. Two shadings meet along the pieces' straight edges: a colour step at a rung boundary (W16) and a straight line
  between kinds of ground (B233).
- **The far sea's two tones.** Over the deep sea no tile exists, so rung 12 is never built there and the coarser rows' rung stands.
  Near the coast rung 12 stands on the tiles. The two draw the water from different depths, so the sea shows two tones along a
  staircase of piece squares.
- **The far shares** (B247: 2.17 MB coded per world version) fold the 8 km nodes' own laws (`substance::node`, the cover law), not the
  solved fine ground.

## 2. What the rulings ask

- **B227:** every rung shows the same view, only coarser; a coarser level's ground is the fold of the finer's.
- **W16:** one shape at every distance; a rung boundary is invisible.
- **B233:** no straight line between kinds of ground at any rung.

Today rungs 13 and up are a second source (the macro world), not the fold of the solved ground.

## 3. The cure

**Every body, one machinery** (the owner: *"all fixes should be fully generic and be applicable and used by all planets"*; B178
Q14). Each planet's and moon's own shard folds its own solved tiles by the same code, the same rule (the advance's set, the folds,
the coder) and the same record. No body is named, and the home planet is only where it is measured first. A body with no fine level
solved yet keeps its rows, the same as the deep sea.

The planet's shard folds the solved ground ONCE PER WORLD VERSION into one record per 8 km node, as B116 part 2 does for the lakes,
and the client reads it from rung 13 up. It is the same machinery as the far lakes and the far shares (`fine::far`, `far_shares`):
an existing bulk arm, the store, the disk cache.

For every node a solved 128 m tile covers, the record holds:

1. **The mean visible surface** (i16 metres). The node's mean of its 128 m cells, the tiles' own level-6 mean.
2. **The wet share** (u8, 255ths). Its cells under the sea or a lake. The far lakes' list retires into it.
3. **The relief's shade.** The mean unit normal of its 128 m cells, two bytes (octahedral), whose length below one is the relief's
   own darkening. A far piece then shades as the solved relief does, so rung 12 and rung 13 meet without a step.
4. **The far shares folded from the 128 m level's own materials** where its tiles exist: the bare rock by the one rock law
   (B372–B376, already the 16 m soil law's fold), the cover and the plants. The macro nodes' laws stay only where no tile exists
   (the deep sea).

The deep sea keeps the rows. They are its solved ground, since no fine level exists there. The shelf's edge then meets on the
tiles' own coarse levels, which are folded from the same rows at their edge.

**Rung 12 over the deep sea.** A piece whose stencil names a deep-sea tile, one the advance never solves, reads the rows at that
rung (`Outside`) instead of waiting (`Missing`). That way rung 12 stands everywhere at its distance and no coarser rung shows through.

The client cannot tell such a tile today. The shard refuses it and sends nothing, so the piece waits forever. The client holds the
node rows only round its eye, so it cannot apply the advance's rule (a node over the sea or under it by less than 200 m) for a far
tile. So the record also carries **the advance's set: one bit per 128 m tile** (138 624 bits, 17 KB), the same rule the shard solves
by.

## 4. Sizes (the SL6 ask)

- **Nodes:** 53 674 tiles × 64 nodes = 3.43 million.
- **Raw bytes:** surface 2 B, share 1 B, normal 2 B, a node's material shares ~8 B in the far shares' own planes. That is about 45 MB.
- **On the wire:** coded by the tiles' adaptive Rice coder over the land mask, as the far shares are (9× on their planes). About
  4–6 MB once per world version per client, kept in the player's disk cache (B86) and read again from disk.
- **The advance's set:** one bit per 128 m tile, 17 KB.
- **The far lakes' list** (~300 KB) retires into it.
- **Shard cost:** one pass over the stored tiles' coarse levels at the shard's start, about a minute on the solve's cores (the far
  lakes' read-back already does the same pass for lakes).

## 5. Order of the work

1. The deep sea's rung 12 reads the rows, by the advance's set (17 KB with the head).
2. The node record from the stored tiles (shard), its crossing on the existing bulk arm, the client's fold from rung 13 up: heights
   and wet share first, then the shade, then the materials.
3. Stills at 20 000 km, 3 000 km and 400 km, and the orbit film again, before and after.

## 6. Built (2026-12-14, ruling B398: "Yes, build it")

- **The record** (`vd_terrain::fine::far`, every body):
  - `tile_far_ground` folds a solved tile's nodes from its 512 m level (the far copies' first, `FAR_FIRST_LEVEL`) by the class rule:
    the share, the wet floor and level, and the dry ground.
  - `SolvedTiles` holds a bit per 128 m tile.
  - `encode_far_ground` / `decode_far_ground` hold the four planes per face, coded by the tiles' adaptive Rice code over masks.
  - `decode_far` reads either form.
  - `fold_level_of` folds a coarser level from the solved dry ground. A block's nodes past the solved tiles stand at the level's own
    mean, under its own water word (else the sea where the mean is under it), so the shelf's edge stays wet.
- **MEASURED on the home planet** (`examples/far_ground.rs`, cluster down, every core): 55 358 stored tiles folded (6 007 finished,
  49 351 far copies), 3 542 912 nodes (822 217 wet), **5.51 MB coded (1.55 bytes a node)**, 56 s. It is kept under the far lakes'
  row, which held an empty list (5 bytes). The record names its own form, so the shard offers it unchanged on `ArtifactLakes`.
- **The 128 m book knows the tiles that never come** (`FineBook::set_solved`): a column over one reads `Outside`, the field under
  the fine ground, and `holds_all` counts it as held, so no piece waits for the deep sea.
- **The client:**
  - It folds each pyramid level by `fold_level_of`.
  - Rung 13 reads the solved nodes' class heights (`FarRows` over the rows; the laws' rows untouched).
  - The far rungs' water follows the fold (`chunks.rs`'s water reader: a solved node's majority class on the rows, the folded
    block's word on a coarser level), before the 8 km mask.
- **Kept off the player's disk cache.** The record comes with the wire at every login (5.5 MB home), as the far shares do. Kept by
  its bytes, an older list came back whole beside the new record and the client took the first. A self-keyed record is owed for the
  cache.
- **Owed:**
  - the shard folds the record itself at the advance's end for a new world version (today the tool);
  - the relief's shade (step 3) and the materials (step 4);
  - the pairs and the orbit film.

## 7. Measured after steps 1–2 (2026-12-14)

- Stills before and after, clouds off, at the same poses (`still47mid`/`still50mid`, `still46midtint`/`still50midtint`,
  `still51low`/`still50low`, `still47orbit`/`still50orbit`):
  - **3 000 km:** the heights and the water now the solved ground's (the peaks' snow stands where the solved ground rises), but the
    rectangles stay.
  - **400 km and orbit:** alike, no regression.
- **THE RECTANGLES' CAUSE, MEASURED by the tint.** The pieces drawn at rung 12 are untinted: their detail maps (materials, finer
  normals) stood on the 128 m tiles. The pieces at rungs 13–14 are red: theirs stood on the 8 km rows (the materials by the node laws
  and the far shares, the normals of the 8 km grid). The two meet along the pieces' straight edges in two tones.
- The cure is steps 3 and 4:
  - **Step 3, the relief's shade:** the mean normal of the solved ground per node, unnormalised, so a far texel's diffuse light is
    its finer cells' mean.
  - **Step 4, the materials:** the far shares folded from the 128 m level's own words where its tiles exist.

## 8. Corrected 2026-12-14: the record never reached a client; the rectangles were rung 12's

- **§7's pairs were void.** Every still since the record was written ends with `far_held []`: no client ever held the far ground.
  The shard read it back from its store (5 506 094 bytes) and sent its 172 parts to the gateway in one tick; 5.5 MB in one tick
  passes the transport's 4 MB retry buffer (B263's limit), and the gateway never had it whole. The 300 KB lake list it replaced
  had always fitted. The differences §7 read between the two stills (the peaks' snow) were the two runs' own, not the record's.
- **The rectangles are rung 12's, not rung 13's.** A tint by rung (`VD_DEBUG_PIECE_STATE=2`) shows the 3 000 km view drawn at
  rung 12 almost whole (rung 13 only at the far sides). The run ends with 65 rung-12 pieces on the rough ground (`rough_resident`),
  lacking 195 tiles: every one of them NEVER SOLVED (the deep sea; checked against the record's solved tiles,
  `examples/fine_ask_check.rs`), and every one NAMED by the gateway's rule. A coastal piece's stencils read deep-sea tiles that
  never come, so the whole piece, its land too, drew the 8 km rows — the cure step 1 built (`FineBook::set_solved`), idle while
  the record never came.
- **What the eye sees is the canopy.** With the canopy law off at every rung (`VD_CANOPY=0`, the control) the rectangles all but
  vanish: on the rows the law reads every place as a ridge (no gathered water), on the tiles the run-on fold (B377).
- **The cure:** the far record PACED on both legs — the shard to the gateway at `FAR_BYTES_PER_TICK` (256 KiB a tick, at least one
  part; `vd_sim::stub::fine_ship`), the gateway to each session part by part in the beat's budget (`lakes_sent` keeps the next part;
  the plants' pieces' rule, B396). Generic: every body's record, any size.

## 9. Step 4 built for the canopy (2026-12-14)

- **The measured cause of the rectangles** (§8): with the record delivered no piece stands on the rough ground (65 → 0) and the
  rectangles stay. The canopy term's own reading (`VD_DEBUG_CANOPY_TERM=1`) shows the canopy words only inside a straight-edged
  square: the client's 25 row tiles. The canopy law (Walter's two layers, B297) reads each node's row (its rain, aridity, height,
  water), so past the row square no texel has a canopy word, and the far shares there still fold the older cover law — named in the
  code as an interim "until the far shares carry the open green". A tint by rung (`VD_DEBUG_PIECE_STATE=2`, rungs 11 and 12 apart)
  puts the whole step inside rung 12.
- **The far canopy** (`vd_terrain::plants::far_canopy`, every body): per far-share cell (4 × 4 nodes) the canopy law's parts over
  its solved samples — each far copy's 512 m cell, its run-on classes, its height and its dry share, the client's own rung-12 reading
  (`LawField::class_parts`); a record without the run-on fold read at the height alone, as the client reads it — and its nodes'
  facts (`LawField::node_canopy`: the stands by the water, the shrubs' code, the open ground's form, the green seasons). The coarser
  levels the weighted fold of the finest. Carried after the far ground's nodes in the same record (`with_far_canopy`).
- **The client:** a texel that reads the far shares' fold reads the far canopy too, and its words come from one assembly with the
  near texel's (`vd_client::ecotone::canopy_forms`; the species group, trunk space and shrub code now the generator's one code).

## 10. The straight lines left after step 4 (2026-12-14, the owner: "the difference between areas is visible and strait lines")

Measured on the 3 000 km pose with three readings (`VD_DEBUG_PIECE_STATE=3` the faces, `VD_DEBUG_CANOPY_TERM=1` the crowns' kinds,
`examples/node_map.rs` the nodes' own fields, `examples/runon_map.rs` the tiles' run-on fold):

- **A dark wedge of shrub texels** (the crowns' code 5/6, no broad leaves) with straight edges, inside the row square and across the
  −Y/−Z face edge. The nodes' own law has no such line (the plants, the rain, the aridity, the height drawn per node: smooth).
  ~~It is the 1 228 stored 128 m tiles without the run-on fold~~ — REFUTED the same day: all 1 228 are deep sea (`runon_map`'s
  owing tiles classified), the re-solve that was started for them stopped. The wedge is THE 8 km WORLD'S OWN BELT TRIANGLE at a
  plate junction (generator 30, registered at B264 with B261's plateau width): a dry, high, straight-edged block the canopy law
  reads truly as shrub land. Its cure is the belts' law at the junctions and a world move (the owner: "resolve is ok").
- **The wedge's other edge is the −Z/+X face edge**, where the row square ends: the near law against the fold. OPEN here (a faint
  step); ANSWERED 2026-12-22, §20 item 8: the row square's edge drew two different laws, and finished tiles beside far copies two
  different waters.
- **The stair-stepped orange patches** — ~~the dormant grass's straw drawn at the nearest material texel~~ (the bilinear green
  blend, `grass_green_blend`, built; it changed nothing there). MEASURED (§11): they are LAND TEXELS DRAWN AS TODAY'S PAINT.

## 11. The plain-paint stair-steps: a land with no bedrock (2026-12-14)

Read with a bench paint of each texel's words path (`VD_DEBUG_TEXEL_PATH=1`: green a far texel with the far canopy, blue without it,
grey a near texel with its law's plants, red without, yellow a texel whose words came back as today's) — the stair-steps are
YELLOW, near the row square and past it alike, and further yellow blotches lie inside the row square. `examples/far_shares_at.rs`
read the stored far shares and the far canopy at the nodes under them: land 255, plants and the far canopy whole (trees 0.43–0.63)
— and THE ROCK PLANES NOUGHT. The record's outcrop rule (S5) names a till's or a talus' gravel, an ejecta's regolith or an
evaporite's salt where no bedrock reaches the ground; the nodes' and the far shares' rock composition holds the five bedrock kinds
only, so it is empty there, and `texel_words_plants` read an empty rock composition as "no land node" — the whole texel (cover,
plants, canopy) today's paint, at every rung past the on-foot one, on every body (an airless moon's ejecta most of all).

THE CURE (client only, no new data): a texel's land is its land weight; where its outcrop holds no bedrock its land is drawn as land
and only the bare share's kind is unnamed — the weathered face its stand-in, a NAMED INTERIM until the outcrop's gravel, salt and
regolith join the rock composition the nodes and the far shares carry (three more far-shares planes: an SL6 ask with its size).

## 12. The far drawing's resolution against the pixel, and the rungs' seams (2026-12-15, measured)

The owner on the 3 000 km still: "quite a lot of parts are blurred … The only thing that should blur the view is the athmosphere"
→ "Yes, let's try that. Please remember, only generic solutions that works for any planets or objects". Two benches, both on the
client's own code over three recorded logins replayed together (`VD_RECORD_ARTIFACT`: the ground stand at 2.7 km, 62.7 km and
2 504 km over lat −28.3°, lon −73.7°):

- `examples/far_resolution.rs` — at an eye, every piece the client's descent draws now, its pixel (the reference view), and the
  spacing of the data each word is painted from by the client's reading rules; then the 128 m level's tiles and levels a
  pixel-sharp drawing would need, sized from the store's records.
- `examples/rung_words.rs` — at a place, each rung's material texels against the mean of the finer texels under them.

**The resolution (the drawn ground's words over the pixel, screen-weighted):**

| Eye | Rungs drawn | Pixel | Colours | Crowns | Relief shade |
|---|---|---|---|---|---|
| 20 km | 6–11 | 24–580 m | ×14–250 (8 km rows) | ×8–41 | ×1.0–1.8 |
| 100 km | 8–11 | 120 m–1.3 km | ×11–57 | ×11–21 | ×0.9–1.4 |
| 400 km | 10–12 | 0.5–2.6 km | ×7–14 | ×7–10 | ×0.9–1.2 |
| 1 500 km | 11–13 | 1.7–5.3 km | ×4–7 | ×4–7 | ×0.5–1.8 |
| 3 000 km | 12–13 | 3.5–7.9 km | ×4–6 | ×4–6 | ×0.5–1.5 |

The relief's shade is at the pixel at every height: the relief is not the blur. The colours and the crowns are several pixels wide at
every far rung, for two causes: (1) THE MATERIAL TEXEL spans `MATERIAL_STEP` = 3.875 geometry cells, while from rung 11 a cell
hands over at one pixel (B125) — so even exact data would be ~4 pixels wide (near the eye the scanned textures carry the detail;
past their last mip nothing does); (2) THE DATA behind the texels: the composition from the 8 km nodes' rows, past rung 12 the far
shares' and the far canopy's 32 km cells.

**The data a pixel-sharp far drawing needs** (the 128 m level's coarse copies, 128 m · 2^k no wider than the pixel, the records'
own coded bytes): 3 000 km 33 MB (19 MB of it already sent by today's asks — rung 12 reads the 128 m far copies — 14 MB new);
1 500 km 45 MB; 400 km 46 MB (26 MB already sent, 20 MB new); 100 km 33 MB; 20 km 17 MB. Every land tile's copies at 512 m–4 km
are already solved on the shard (the advance).

**The rungs' seams** (p95 of the coarser texel against its finer texels' mean): rungs 0–10 within 3.3 colour levels and 8/255 of
the bare share and the crowns; rung 11 over 10 the bare share 27, 12 over 11 38, 13 over 12 (the near words to the far fold) 42,
the crowns 14 / 25 / 34, the grass 22 / 31 / 43. From rung 11 the words switch from the fine levels' placements (the bare share by
the soil's potential over the cells, the canopy over the 128 m run-on) to the nodes' and the far folds' values, which are not the
mean of those placements.

**The cure both point to (generic — read from each body's ladder, lattice and fine levels):** past the rungs whose textures carry
the detail, each piece's words PER GEOMETRY CELL (the fine plants word's grid, B359, made the far rungs' whole word set), read from
the 128 m level's own coarse copies at the level no wider than the cell — the fold of the very laws the finer rungs draw (B227), one
source from rung 7 to where a 4 km cell is under a pixel; the nodes' rows and the 32 km folds only past that (the limb). Two ways,
for the owner: (a) the client builds the words planes per tile ahead from the copies it receives (no new data; client CPU — today a
piece's 18² texels cost ~90 ms, per cell is ~15× without the planes ahead); (b) the shard computes them once per world version with
the far copies (as B386 for the plants, B398 for the far ground) and the client only draws them (an SL6 ask: its size measured on
the bench first).

## 13. Option (b) measured: the shard's words per far copy cell (2026-12-15, the owner: "B")

The owner chose (b) — the planet's shard computes the far rungs' words once per world version, the client only draws. Two benches
on the home planet's store (the cluster down), both running the shard's own laws:

- `examples/far_words_size.rs` — every stored 128 m tile (55 358: 6 007 finished, 49 351 far copies), at each far copy's 512 m cell
  (level 2): THE CANOPY LAW over the cell's run-on classes, height and dry share (`LawField::class_parts`, the call the far canopy
  folds to 32 km today: the trees, the open green, the herbs, the grass, the shrubs, the shrubs' height, the willows' wet); THE BARE
  ROCK, each node's landslides' share placed over its cells by the steady soil law's potential on the copy's own heights (lowest
  first, as the 16 m plane places it — the placed share keeps the nodes' own, 0.004 against 0.005 of the land); THE ROCK by the
  outcrop rule at the cell's own height (the materials as drawn: the coarse and fine members, the basement, gravel, salt, regolith —
  so §11's missing kinds are carried at these levels). Levels 3–5 the land-weighted means; each plane coded per tile and level by the
  records' coder.
- `examples/far_words_fine.rs` — 200 finished tiles with their eight neighbours finished: the same words at the 128 m level's own
  cells (the run-on routed over the 3 × 3 window, halo 64, as the client's near reading routes it), folded to 256 m … 4 km; and at
  512 m against the words from the same tile's far copy, cell by cell.

**The size** (KB a tile, the planet's means; the shard's time 0.27 s a tile on one core, the planet 31 min on ten):

| Level | Canopy | Bare | Rock (kinds) | **Words** | Copies' heights + water | Copies' run-on |
|---|---|---|---|---|---|---|
| 2 (512 m) | 25.06 | 0.58 | 5.62 | **31.27** | 20.97 | 41.67 |
| 3 (1 km) | 5.61 | 0.16 | 2.17 | **7.94** | 5.55 | 14.83 |
| 4 (2 km) | 1.34 | 0.04 | 0.65 | **2.03** | 1.51 | 5.02 |
| 5 (4 km) | 0.42 | 0.01 | 0.22 | **0.65** | 0.45 | 1.69 |
| 2–5 | 32.43 | 0.79 | 8.67 | **41.89** | 28.48 | 63.21 |

The canopy's planes (2–5): trees 8.1, open 9.5, herbs 6.3, grass 4.0, shrubs 0.5, shrubs' height 0.5, wet 3.8 KB — the far texel's
words read all of them (`ecotone::far_canopy_forms`). The rock as three kind planes (strongest, second, split) is 61 % of the same as
seventeen share planes.

**THE RUN-ON LEAVES THE CROSSING.** The client's only reader of the far copies' run-on classes is the canopy law's far reading
(`ecotone` `Ground::Classes`, B377), which these planes replace; the store keeps them (the words' input). A tile's far copies then
cross at 28.5 + 41.9 = 70.4 KB against 91.7 KB today (−23 %). The pixel-sharp views by §12's needed tiles and levels (the planet's
per-tile means): 3 000 km 17.5 MB (today's form 33.2 MB; today's blurred login receives 19 MB); 1 500 km 25.3 MB (45.3); 400 km
34.3 MB (45.7; today 26 MB); levels 2–3 at 100 km 18.6 MB (20.9). The store +2.3 GB (55 358 × 41.9 KB).

**THE FINEST LEVELS (rungs 7–8).** The words at the 128 m and 256 m cells: 471 and 128 KB a finished tile against its own levels'
307 and 84 KB — too large to send; the client holds those tiles' rasters and routes their run-on already, and makes the 16 m planes
ahead itself (B379), so the 128 m planes are made the same way: no new data.

**THE SEAM at the rung 8/9 switch** (the 128 m words folded to 512 m against the far copy's words; 2.32 million land cells, 255ths):
crowns mean 2.4, p95 6.0 (over 8: 4.6 %, over 32: 2.5 %); grass mean 1.8, p95 9.7 (5.8 %, 1.8 %); bare mean 4.8, p95 15.9 (6.3 %,
4.0 %); the strongest rock the same in 99.7 %. Today's far seams (§12): the bare share 27 / 38 / 42 at rungs 11 / 12 / 13, the crowns
14 / 25 / 34, the grass 22 / 31 / 43. The far levels' words are the same for a tile finished or far (both from its level-2 copy), so a
tile's arrival as finished never changes its far view.

**The design (b):** the shard folds the words beside the far ground (`far_ground`'s pass, once per world version, from the stored
copies — no tile solved again) and keeps them with each tile's far copies; the far copies' record carries them in place of the run-on
classes (a new record form; the levels ship apart as today); the client draws one word per geometry cell — rungs 9–12 the level whose
cell is the geometry's, rungs 13–14 the 2 × 2 / 4 × 4 means of level 5, rungs 7–8 its own 128 m planes made ahead, rungs 4–6 the 16 m
planes as today; the 32 km far shares and canopy only past a 4 km cell under the pixel. The trees' KINDS stay the nodes' facts (the far
canopy's cells past the row square). Generic: every body's own copies, laws and record; a body without life codes no canopy plane.
SL6 asked with this size.

## 14. Built (2026-12-15, ruling B399: "Yes, replace run-on (Recommended)")

- **The generator** — `vd_terrain::plants::far_words`: `tile_words` (the first level's sums cell by cell — the canopy law over the
  cell's run-on classes, the bare rock by each node's landslides' share placed lowest potential first on the soil law's window,
  the outcrop rule at the cell's height — then each coarser level the land-weighted mean, the rock's shares folded before its two
  kinds are named), `encode_level` / `decode_level` over the level's land (`mask`: a height, not wholly wet — what the copies say),
  the store's row (`encode_tile`, `tile_blocks`). `LawField::landslide_share` and `sea_m` for it.
- **The record** — `fine::tile::WORDS_RANGE_FORM` (9): a levels' record whose levels from 2 carry one words' block in place of the
  run-on fold's eight planes; `with_far_words` makes it from any levels' record and a row's blocks, `decode_water_range_words` reads
  it; the gateway's label, the river list's slot and the older readers pass it; `carries_far_words` / `owes_far_words` for the
  client's disk (as B377 §4). Wire minor 49, the floor 49.
- **The store** — `FineForm::FarWords` (family 21) under the tile's own input word; `examples/far_words.rs` folds every stored tile
  (its soil window reads its neighbours' level-2 cells through a bounded `FineBook`, across a face's edge in the face they fall on —
  `FineBook::key_at`).
- **The shard** — `fine_source`: each named 128 m tile's row read once with it (`State::far_words`), its levels' records sent in the
  words' form where the row holds every far level (`far_words_range`); `VD_FAR_WORDS=0` the before.
- **The client** — `artifact_book` decodes the form and holds each level's words (`FineBook::insert_water_words_from`, `word_at`,
  `holds_words`; a record bringing words the book lacks is no duplicate); the disk keeps it in place of an older record and forgets
  an older far record (re-asked); the far forest's reading takes the words where held (`ecotone::Ground::Words`, in place of the
  law over the run-on fold); THE PIECE'S COLUMNS at rungs 9–14 carry the words' crowns and bare rock in the fine plants word
  (`substance::far_word`: rung `7 + k` is level `k`, coarser rungs the exact mean of the level-5 cells under the column; the kind the
  material texel's), so the shader draws them per geometry cell with no change; `VD_FAR_WORD_CELLS=0` the texels' resolution.
- Targeted tests: the words' code and row, a cell's word, the record's form, the book's words, the client's ingest, the wire's pins.
- **Rungs 7–8** — the client's 128 m planes made ahead (`canopy_ahead`, `PlaneKey` = level + tile), read per column by
  `Field::l1_column` (§15).
- Owed (DEFERRED D-TERRAIN-26): the shard's own pass per world version, the grass and the rock kind per cell, a lifeless body's words,
  the per-cell plane's seam measured at each rung change, the all-lake texels' paint (§15), HR5.

## 15. The pairs (2026-12-15, one session each, fresh tile caches)

- **The pass** — `examples/far_words.rs` over the stored home planet: 55 358 tiles, 2 324 MB of rows; the client keeps the words'
  form for 12 863 of the orbit's records (form 09) and 4 955 of the 63 km pose's.
- **3 000 km** (`far_s:3994`, `VD_FAR_WORD_CELLS=0` against the default): the coast's mountains, the valleys' forests and the bare
  crests take each geometry cell's own word; the texels' resolution (one word per 3.9 columns) left them a soft wash.
- **2 500 km** (`orbit:401`): the craters' rings and the island's forest edge crisp per cell. The island's pale blocks (15–30 km,
  staircase edges) stand in both stills AND in the run-on's still the night before (`client-v22-rb36`): not the words' — an older
  defect, its cause read next (the debug paint of the texels' paths).
- **63 km** (`mid:400`, rungs 7–10 in view): per cell the valleys' forests and the bare crests stand apart; per texel (and the run-on
  before) one pale wash over the range. Rungs 7–8 drew the texels' words in these stills (their 128 m planes ahead came after).
- **Rungs 7–8 built** (`client-v22-rb38`: `canopy_ahead` makes every finished 128 m tile's plane ahead, `Field::l1_column` reads it at
  a rung-7 or rung-8 piece's column; under `VD_FAR_WORD_CELLS=0` too). The 63 km pair again: the frame equals rb37's within 0.01 %
  of its pixels past three levels (mean 0.23 levels) — no change seen at that pose; a 9 km pair (`low:988`) judges them.
- **The island's pale squares — a first guess refuted**: the grass's season voted at each node's own row height where no finest
  level is held; the seasons now read at the books' finest held coarser height (`client-v22-rb39`, B303's `coarse_height`;
  `VD_SEASON_FAR_HEIGHT=0` the before) — the pair in one session IDENTICAL on the island (1.7 % of pixels past three levels, all of
  them two sea pieces). Kept (the plants' own height), not the cause.
- **The cause, measured** (`VD_DEBUG_TEXEL_PATH=1`; `examples/far_words_map.rs`, the stored words drawn a pixel a cell): the pale
  squares stand under the debug paint (cover and rock grey) — they are the gaps in the crowns — and the stored words carry them: THE
  BARE ROCK placed each node's landslides' share inside the node's own square alone (`tile_words`), so a node near share one turned
  its whole 8 km square to rock beside a neighbour's forest (B233). THE CURE: B376's blend, as the client's planes place it — each
  node's threshold over its own square (the tile's ring of nodes included: the soil window's margin a node and a cell,
  `far_words::soil_margin`, exact since the soil law reads a 3 × 3 window), each cell the four nodes' verdicts blended by their
  weights (`blended_bare`, its test). Every tile's words computed again: 55 358 tiles, 2 329 MB (42.1 KB a tile — the island's
  mountains 62 KB, the planet's mean unchanged). A real defect of the words, cured — but NOT the island's pale squares: the
  render after it is the same (`client-v22-rb39`, `still78orbit`).
- **The squares' real cause, measured** (one login a still, `orbit:401`): the clouds off — the same squares; the bench's kind paint
  (`VD_SURFACE_PARTS_OFF=524288`) — they are a PLANT KIND (the grass) beside the soils under the crowns, in the material texels'
  steps (rung 12: a texel 15.5 km, the bilinear field of a 15 km lattice); the canopy paint (8388608) — the crowns per column. The
  cover's kinds (and the far grass term's share) were the texels' while the crowns stood per column; B359's per-column step moved
  only a LITTER's split.
- **A first cure tried and REVERTED** (`client-v22-rb40`, pairs in one login at 2 500 km, 3 000 km and 63 km against
  `VD_COLUMN_SWARD=0`): each column's open plants' share and its texel's mean in a second per-column plane, the shader moving a
  plant kind's split and the far grass term's share by the column's departure — the island's squares UNCHANGED (1.6 % of its
  pixels, white specks where the grass term's ratio ran away), 3 000 km 4.4 % (barely seen), 63 km 0.15 %. Why: the drawing keeps
  each class's TWO HEAVIEST KINDS over the four texels round a pixel; where the grass overtakes the soil under the crowns the pair
  itself switches along the texel lattice, and a split's shift inside a pair cannot move that switch; and the column's reference
  (its own texel's mean, a step at the texel's edge) is not the drawn texels' bilinear field. THE CURE IS THE OWNER'S CHOICE
  (the report): (A) the far texels' words at the columns' resolution, or (B) the kinds' weights moved per column before the two
  heaviest are chosen, against the bilinear reference — the owner: (B) (ruling B400).
- **B400's measurement before its build — the squares are the CROWNS' KIND** (one login a still): the grass term off (`VD_GRASS=off`)
  — the same squares; the canopy paint read by its channels (red = cover × the broad-leaved share, green = cover, blue = trunk space):
  the pale squares are BROAD-LEAVED crowns beside conifers, the kind's code a far column took from its NEAREST MATERIAL TEXEL
  (`texel_code`; a code is never filtered) — the 16 m path names each column's kind by its own nodes (`stand_pair`), the far path did
  not. A column's mean over its held land cells alone (a sea or lake cell, a tile without words left the column unwritten;
  `VD_FAR_WORD_PARTIAL=0` the before) measured: rung 12's written columns 48.8 → 51.2 %, no change seen — kept, lawful.
- **THE CURE (`client-v22-rb42`)**: each far column's crowns' kind by its own nodes (`ecotone::Field::column_code`, shared with the
  16 m path: the shrubs' code where they outweigh the trees, else the stand's two kinds by the nodes' weights), the texel's code only
  where no node names a stand (`VD_FAR_COLUMN_KIND=0` the before). THE PAIR (one login): the island's squares GONE — its broad-leaved
  stands' edges the ground's own; 3 000 km 0.37 % of pixels; 63 km 1.26 % (nothing new seen); the frame 38.3 against 38.6 ms
  (2 500 km), 32.9 against 34.9 ms (63 km).
- **The 9 km pair** (`low:988`): IDENTICAL (0.00 % of pixels past three levels) — the frame looks down on the near rungs'
  mountain (its trees drawn), no rung-7–8 piece over a held 128 m tile in view; rungs 7–8's look still unjudged.
- **A further finding** (the same paint, yellow): beside small lakes a few texels whose four nodes are all lake draw today's paint
  (`TODAY`, the weathered face's orange in zig-zag steps) where the finer ground draws land — the far fold cannot fill them, it folds
  the same nodes. Registered (D-TERRAIN-26); the cure proposed: such a texel reads its words from its nearest land nodes.

## 16. The descent film's three defects (2026-12-16, the owner on the film from 20 000 km)

The owner: *"tiles becoming lighter and then becoming normal again"* (the water), *"clouds flickering from time to time when
approaching"*, and *"between 1:42 and 1:47 details are not blended but loaded like a wave"*. Each traced on the film's own path
(`far_s:993`, the descent's pilot) in one session a pair, fresh tile caches, the clouds on.

- **THE LIGHT WATER — CURED (`client-v22-rb43`).** MEASURED first: the light bays are drawn by rung 12 while rung 11 is pending (the
  probe's rungs; ~600 pending, 3–4 rung-11 pieces drawn); the sea's own words (depth, wind, slope variance) are the same on both
  rungs over the same water (`examples/chunk_bench --sea-rungs`: 31 813 shared bins, every median ratio 1.000). THE CAUSE: a piece
  over a pending finer piece opens that quarter (`terrain::open_quarters`: its ground stands at its own height there) by REWRITING
  ITS TAG — but only the ground's mesh and its probe twin took the new tag; the piece's sea sheet and its floor under the water are
  child meshes drawn by the same fade shader with the tag they were spawned with. So over an open quarter the ground stood at its
  own height while its sea sank by the rung's whole sink (≥ 6 km at rung 12), and the air marched down to the sunk sea through the
  sea-level air (B26): pale water until the finer ground landed. THE CURE: a piece keeps its RIDERS (`Drawn::riders`: the sea sheet,
  the floor, an ablation's parts) and every rewrite of its tag reaches them (`Drawn::retag`; `VD_RIDERS_RETAG=0` the before) — the
  same for every body. THE PAIR (`water90off`/`water90on`, 1 600 → 600 km): the before's light rectangles in the bay and the open
  sea at 1 594 and 1 468 km, none after at any height — while the after's run held ~1 000 pieces pending to 1 340 km (the harder case).
  At 1 594 km 2.9 % of the sea lighter than the matched frame of the other run before, 1.2 % after (the clouds' drift the rest).
- **THE WAVE (1:42–1:47, 129 → 75 km) — the rung-8 ring's plant words.** MEASURED: no loading behind it (2–16 pieces pending); the
  front is the rung 8/9 boundary (the probe's rungs, rung 8's pieces 14 → 237 over the stretch); the kind paint (524288) shows no
  kind stepping at it; the river paint (33554432) only the large rivers on both rungs; the CANOPY PAINT (8388608) shows the gully
  forests' network in the rung-8 ring (the client's own 256 m planes, `Field::l1_column`) and none in rung 9's far words (512 m:
  the gullies 0.3–1 km apart average out). The detail map's normals carry the finer rung's texels where the piece is whole and its
  own across the fade-out band (`mix(own, fine, whole(d) · arrival)`), so the coarser piece takes over without a step; the plants
  word carried one word a column with NO band — every rung's edge a step from its words to the coarser's, swept outward by the
  descent. THE CURE (built, `ladder_fade.wesl`'s `fine_plants`): across the piece's fade-out band and over its arrival the words go
  to their own two-by-two fold — a coarser cell is a pair of the piece's columns (62 columns, an even start), read between the
  coarser cells' centres as the coarser piece reads its own — by the detail map's own weight (`plants_whole`); the bench's switch
  `VD_SURFACE_PARTS_OFF=4096` the before. THE PAIR (`client-v22-rb44`, `wave94noband`/`wave94band`, one session, the clouds'
  clock held at 1 035.6 s so both runs fly under the same clouds; 140 → 70 km, the rung counts equal frame for frame): the
  ground's sudden detail — tiles of 32 px whose fine-detail energy (the frame less its 3-px blur) rises by half again in one
  recorded frame, every tile holding a white pixel left out as a cloud's — 58 before, 13 after (by twice: 8 → 0; by 1.3: 1 181
  → 629). In the strips at the front (88 → 84 km) the gully network beyond it sharpens from one frame to the next before, and
  comes in over the descent after. THE BAND CURES THE WAVE. Its price: while the ring is young (rung 8 first draws at 132 km)
  its pieces stand in their fade-out band, so the network there reads part-folded — at 88 km even the nearest rung-8 ground is
  softer than the before's at the same height, as the coarser rung draws it at the band's outer edge; a piece whole by its
  distance reads its own words as before.
- **THE CLOUDS' BLINK (140 → 70 km) — the cover map's grid sliding over the ground.** MEASURED in the frames: a cluster of small
  cumulus on in one recorded frame of three (frames 0.76 s apart; ~2.3–2.5 s a period) while its neighbour stands; whole-frame
  counts (8 × 6 tiles, a tile's brightest pixel ≥ 150 and 8 levels over both neighbouring frames) 4–14 a run. RULED OUT one by
  one: the field's time (it blinks with the clouds' clock held at 1 035.6 s, `VD_CLOUDS_SECONDS`), the checkerboard (6 without
  it), the history (11 without it: whole clusters marched in one frame only), the layer's samples (7 at 32 a crossing,
  `VD_CLOUDS_COST=layer32`), the march's 64-frame jitter cycle (12 with one pattern every frame, `VD_CLOUDS_COST=jitterhold`)
  and the light (the march's opacity, `VD_CLOUDS_DEBUG=6`, blinks the same: it is the clouds' density). A STILL EYE does not
  blink (100 km, the clock held, 90 consecutive frames: the small cumulus within ±3 levels) — the debug view 12's earlier 0 was
  another population (it draws one draw of the field). THE CAUSE: the cover map (`clouds_cover_map.wesl`, 1 024 texels over the
  eye's cap, 2.9 km a texel at 100 km) is baked again centred on the foot each eighth of a texel (the foot travels ~1 000–1 300
  m/s here, a bake every ~0.3 s), so its grid slides over the ground and comes back to the same phase each texel of travel —
  2.9 km at ~1 150 m/s: 2.5 s, the blink's period. The bake folds the parent's octaves finer than its texel by the pixel's
  rule (from a quarter of the octave's scale to its whole scale), which keeps 74 % of an octave two texels wide; those cells
  are POINT-SAMPLED at the texel centres, at the grid's own limit, so a place's cover swings with the grid's phase and the
  cumulus at their threshold switch. THE CURE — THE MAP STANDS ON THE GROUND (`clouds.rs`'s `COVER_ANCHOR`, on by default,
  `VD_CLOUDS_COVER_ANCHOR=0` the before): re-centred only when the foot has moved a quarter of the cap's reach, its reach a
  quarter wider over a quarter more texels (1 280: the texel the cap's own); a bake for the wind, a storm or the record keeps
  the centre and axes; a re-centre moves the map by whole texels of its own grid with its axes carried along the great circle
  (`anchored_frame`; its test MEASURES the new texels within 0.001–0.044 of a texel of the old up to 160 km from the eye,
  0.18–0.55 at 1 100–1 700 km, against the before's new grid each eighth of a texel). THE PAIRS (one session each, the
  descent 140 → 70 km): the clock held — blinks 4 → 0 (`move96ctl`/`move96anchor`, `client-v22-rb46`), the cluster steadily
  absent where it blinked; the live clock — 4 and 5 in two earlier runs, 0 over 80 frames (`live96anchor`). The reach's
  quarter-octave step inside the record (106 km) shows no pop. AND THE COST: every bake had marched all six shadow cascades
  again (~3 a second at the foot's 1 150 m/s; now one bake a quarter reach) — the saving NOT MEASURED: the capture's own
  writing sets its frame rate (session 96's 203 → 401 frames over the record was one pair; in session 97 the clock-held pair
  drew 132 and 137, and one build read 135 and 261 ms a frame in two runs; the summary's `frame_ms` is one reading at
  20 000 km before the descent). THE FINAL FORM'S PAIRS (session 97, `client-v22-rb47`, the map 1 280 texels and on by default,
  one session): one-frame clouds 16 → 0 with the clock held, 12 → 1 on the live clock.
- **THE LIVE RUN'S RESIDUALS (session 97's `live97`; the client's log against the frames' eyes).** Two moments changed clouds
  across the frame at once, both one-time changes, neither a repeating blink: (1) frames 36 → 37, a pair of small cumulus gone —
  frame 37's eye stood 106 373.8 m over the sea, the logged height of the cover map's reach step (83 → 82 quarter octaves) and
  of the shell's step; the texel changes 19 % there and with it the fold and the grid, so a cloud at its threshold re-rolls;
  (2) frames 34 → 35, the clouds' self-shadow shading appearing in one frame at ~109–110 km over the sea, where nothing is
  logged (the held run `held99nofade` shows the same at the same height, frames 17 → 18; the cause not pinned — a shadow
  cascade's own extent step or a bake's march of all six; the runs with the fade on show none). A THIRD MECHANISM READ IN THE CODE: a bake because the fastest wind has carried the cover a texel
  (`COVER_MAP_DRIFT_TEXELS`) samples the field again at the same ground points, so the clouds slide up to a texel against the
  grid at once — the eye's grid-phase swing driven by the wind (every ~4 min at 100 km, every ~30–60 s on the ground, whose
  texel is 0.4 km). TWO CURES BUILT (`client-v22-rb49`, on by default, each behind its switch): THE MAP'S WIND EPOCH
  (`COVER_EPOCH`, `VD_CLOUDS_COVER_EPOCH=0` the before) — the texel at `p` holds the place `x` the air standing at `p` at the
  epoch has reached, `x = p + u(x)·(t − epoch)` (the readers' own step, solved in the bake by two fixed-point steps), so a bake
  for the drift samples the same air; the epoch moves on once the fastest drift since it passes half the anchor's margin
  (the margin holds the foot's wander and the drift together); and THE FADE (`COVER_FADE`, `VD_CLOUDS_COVER_FADE=0`) — a bake
  over a map writes the other of two textures and the readers mix the old map out over 2 s of the display's time (no bake
  during a fade; the cascades marched again at its middle and end), so a reach step, a re-centre, a season's step and the
  field's own change between bakes thin or grow a cloud instead of switching it. MEASURED SO FAR: not breaking — the
  time-lapse descents (the clouds' clock at 60×) look the same with and without the epoch; the held run with the fade
  (`held99`) shows no one-frame cloud and no step at all (the fade off: two, the lighting step at 17 → 18 and one at 92 km),
  and the live default descent (`live99`, the cumulus cluster in view) none in 47 frames, the reach step passing silently —
  single runs over different populations, not a matched pair;
  the benefit NOT YET SHOWN on a film: the time-lapse populations (60× puts the record hours of cloud time away) and the
  held run at the live pair's second (its map was baked up to minutes earlier in the live run) held no cloud at its threshold
  at a bake, and the reach step in `held99nofade` (frames 19 → 20) changes nothing there.
- **A FINDING ON THE WAY (registered)**: the canopy paint shows the crowns' kinds (broad-leaved against conifer) in blocks a few
  kilometres across with straight, stepped edges on the node lattice — the code is the two heaviest species groups by the nodes'
  bilinear weights (`Field::stand_pair`), so the leading group switches where those sums cross. Not seen in the default picture
  at these heights; a B233 question owed its own still.

## 17. The rung 8/9 wave — documented for the future fix (2026-12-17; ANSWERED in §20, 2026-12-22)

The owner on the new descent film (`descent_orbit100on_to_landing.mp4`, `client-v22-rb49`, every §16 cure on): "1:39-1:45 - the
rung change still as wave. Can we blend it? In general, would the blend work better for all far rungs? The rest looks good for
now" → "Shard folds 128 m (Recommended)" (ruling B401) → "Commit all, document for the future fix" (ruling B402).

**WHAT IT IS (MEASURED).** 1:39–1:45 of that film is 112 → 62 km: rung 8 first draws at 132 km and its ring grows from ~100 to
~280 pieces over the stretch (rung 7 from 66 km). On the PLAIN left of the mountains a fine dendritic gully network (pale valley
lines with their relief) covers ground that is smooth the frame before; with the recordings' probe pictures (the rung code a
pixel) the network stops exactly at the rung 8/9 edge and appears as that edge sweeps outward — rung 8's side drawn with it,
rung 9's side smooth (the plain crops `film100/plain_seq.jpg`, `plain_before_after.jpg`, the scratch folder). On one ground patch
crossed by the edge the fine detail doubles in ~1.7 s of film while the mean tone moves 1.5 levels: a detail front, not a tone
step. In the mountains the same edge changes little.

**WHAT WAS TRIED (each a same-pose descent 140 → 70 km, the clouds' clock held at 1 035.6 s, fresh tile caches):**
1. THE BLEND OVER EACH RUNG'S WHOLE TERRITORY (`ladder_fade.wesl`'s `detail_whole`; the detail map's finer half and the plants'
   words handed over log-linearly in distance from the fade-in band's outer edge to the fade-out band's, every rung): the
   pictures at the same heights 0.7 levels apart, the front the same (session 100, `wave100band`/`wave100terr`). KEPT AS A
   BENCH'S SWITCH (`VD_DETAIL_TERRITORY=1`); the default hands over across the fade-out band alone (`DETAIL_BAND`).
2. THE FAR WORDS AS THE FOLD OF THE NEAR LAW (ruling B401): `vd_terrain::plants::far_words::tile_words` takes its first level at
   any level (`FirstLevel::level`, a finished level's own routed run-on `FirstLevel::areas`); `examples/far_words.rs` computes a
   FINISHED tile's words from its 128 m cells (the run-on routed over its finished neighbours' cells as the client's planes route
   it, `runon::inner_areas`, `HALO`; the soil window at the same cells) and folds them to 512 m … 4 km; a far-copy tile keeps its
   copy's 512 m law (`--copies` the before, `--compare` both paths a tile). MEASURED (`--compare`, a spread of finished tiles): the
   trees and the grass within 2/255 on most tiles; the bare rock the same area placed differently (|d| to 73/255 a 512 m cell —
   the 128 m law along the fine crests and gullies, the 512 m law in blobs) and on dry tiles the trees up to 48/255 apart. THE PASS
   RUN on the home planet's store: 6 007 finished tiles, 250 MB of rows in 20 min, none refused (same keys: no extra disk). The
   pictures at the same heights 1.3 levels apart (mostly the mountains), THE FRONT THE SAME (session 101). KEPT.
3. NEVER SHADING FROM A GROUND COARSER THAN THE PIECE'S OWN (`detail::detail_map_at`): a counter (`VD_DEBUG_DETAIL_GROUND=1`, every
   map's rung and the ground its fine level stood on, to stderr) found a third of rung 9's maps on the descent (244 of 749) and
   a third at rungs 11–13 built with their fine level on the rough view — the 8 km rows — where the finer ground had not landed;
   rough builds rose steadily over the record while whole builds stalled; at a still eye (`hover103`, 112 km) the rough builds
   slowed and the whole ones rose (the pieces rebuilt as the finer ground landed). Now such a fine level is the piece's own level
   spread (the piece built again as before). The pictures unchanged (session 104, `hover104`/`desc104`). KEPT (a correctness rule).
4. THE MEAN LEVELS ASKED ONE COARSER PIECE FARTHER (the next coarser rung's whole piece as the ask's margin past each level's
   reach, `vd_terrain::artifact::fine_level_margin_m`): the maps without their finer level 240 against 244 — no change: the
   finer ground had not landed yet, not never asked — and every fine level (the 16 m tiles near the ground too) asked farther,
   its bytes unmeasured. KEPT on the owner's word (ruling B402: "Let latest fixes be there, don't revert").

**WHAT IS LEFT, for the future fix** (as written before session 105; its answer below). None of the four changed the front, so its carrier is not the detail map's finer half, not
the plants' words and not the far words' law. Unmeasured candidates: (a) the relief itself — the 128 m level's drainage channels
(0.5–1 km apart on the plain) are resolved by rung 8's own 256 m geometry and averaged away in the 512 m mean rung 9 stands on
(the plain at rung 9 smooth even at a still eye, `hover103`/`hover104`), so the network is a 256 m feature that only rung 8's
geometry and normals hold; (b) the narrow rivers' own drawing (the river list on the top's sheet, R1–R3) if it stops past rung 8;
(c) the ground textures' layers chosen by the words per rung. THE NEXT EXPERIMENT, built and started (session 105, `client-v22-rb53`,
the hover at 103 km where the edge crosses the plain): the default against `VD_CANOPY=0` (the canopy law and its words off) and
`VD_DEBUG_FINE_OWN=1` (every detail map's finer half the piece's own level) — the carrier is the removal that makes rung 8's side
look like rung 9's. If it is (a), the cures to price: the rung 9 geometry or normals from the 256 m level where held (the finer half
the shade reads, B124's intent), or the relief's fade over rung 8's territory toward its 512 m fold (the blend done on the shape's
shading, not the words). The measuring tools: the probe pictures (each recording's `probe/`), `scratchpad/tools/front_excess.sh`
(the switching pixels' change against their neighbours'; 1.19–1.23 in every run so far — it did not separate the variants), the
per-tile sudden-detail count `detail_steps2.sh`, the counter above.

**SESSION 105'S ANSWER (CORRECTED in §20: the net is the canopy law's, but its cause is the wooded valley lines and the bare crest
lines drawn as wide as a whole 128 m cell, not the channels' open banks) (2026-12-17, the hover at 103 km, `client-v22-rb53`, the clouds' clock held; `cmp105/full.jpg`,
`cmp105/zoom.jpg` in the scratch folder).** The default against `VD_CANOPY=0` at the same pose: with the canopy law off THE PALE
DENDRITIC NETWORK IS GONE — on rung 8's side and on the patches of rung 9 that drew it — and the plain shows only its relief's
shade. So the network the front reveals is THE CANOPY LAW'S OWN PATTERN: bright open lines along every channel line with dark
forest between them, each line 2–4 pixels wide at 103 km (some hundreds of metres), far wider than the streams that carry them —
the channel lines' cells drawn open (the channels and their banks the river's ground, no tree on them, B228; the trees on the dry
share of the finest water held, B306) at the resolution of the level that resolves the lines; where rung 9 stands on a far-copy
tile (its 512 m law) the lines are not resolved and the ground reads as closed forest. CANDIDATE (c)'s "words" is therefore the
carrier after all — not the far words' LAW (try 2) but the near words' channel lines, which no far fold holds. The `VD_CANOPY=0`
control draws its own defect (blue-violet node squares: the control's stand-in, not the default's). The third run
(`VD_DEBUG_FINE_OWN=1`) did not run (the disk under 8 GB at its start). THE FUTURE FIX, to measure and price first: (i) whether
the open channel lines are lawful at their drawn width — the channel's own share of a cell (its width from the river list, Parker
2007) against the share the plants' words give the cell; a 128 m cell with a 3 m stream is 2 % open, never whole — and (ii) the
far fold of that share at every rung (the same view, only coarser: B227), so the lines fade in by the pixel, never by the rung.

**THE CLIENT'S DISK.** A changed far-words row keeps the tile's input word, and a client's disk keeps a far record without the
words' version: a client that cached these tiles before the pass keeps their old words until its tile cache is cleared (the
captures start empty). A version on the record (or the world move's new word) is owed with the next change of the words. (GIVEN in
§20 item 6: the cache's mark names the words' version.)

## 18. The descent checked at every level (2026-12-19; the owner: "check descent on all levels … no sims … show it to me")

The film: 20 000 km to the stand on the soil, the game's defaults (no bench ramp), `client-v22-rb95`, a fresh tile cache
(`film153/descent_orbit_to_stand_b412.mp4` in the scratch folder, sent as the "before"). No frame-to-frame step above the
landing (`tools/colour_steps.py`: every step it flags lies in the landing's dive through the crowns and the stand's turn). The
changes the eye sees are slow fronts and switches:

1. **THE FAR CANOPY'S 128 m LAW AGAINST THE 16 m FOLD** — the rung 8/9 wave and the plains' colour on every far rung.
   `examples/canopy_levels.rs` on a 128 m tile with all 64 16 m tiles (NegZ 124 56, a plain beside dissected uplands): the
   client's 128 m plane (rungs 7–8; the far words fold the same law) 0.674 crowns against the fold's 0.504, RMS 0.30 a cell;
   the plain 0.753 against 0.445, the uplands 0.540 against 0.564, the channel cells +0.35 (every point of a 128 m cell read
   at its OUTLET's whole upslope area). B371's three readings: no run-on 0.395 (RMS 0.160), the outlet's area 0.832 (0.347),
   the power law's expectation 0.475–0.572 (0.134–0.140); on a mountain tile the outlet's area holds (0.036) and the power
   law with β 0.43 does better (0.031). The expectation (Rodríguez-Iturbe's law, β 0.43, 8 quantiles,
   `patches/drainage_quantiles.patch` in the scratch folder) halves the error but leaves the far canopy flat (sd 0.01 against
   the fold's 0.07–0.12) and the plain too dense (0.586). RULED B414: the sub-cell law researched first
   (`docs/investigation/2026-12-19/subcell_canopy_sources.md`), adopted together with the drainage expectation in one change.
2. **THE PLAIN'S 16 m RUN-ON STOPS ON FLATS** (the sub-cell study's B0): on that plain 30–76 % of a 16 m tile's cells have no
   lower neighbour, nearly all exact flats of the quarter-metre heights; the run-on passed water only on a strict drop, so the
   plain gathered none (crowns 0.42–0.45 there against ~0.6 on the uplands, under 1 % flats). RULED B415: FLAT ROUTING
   (Barnes, Lehman & Mulla 2014 after Garbrecht & Martz 1997, `fine::runon::flat_mask`) benched, then adopted; the 16 m
   plants computed again once.
3. **THE SEA'S FAR COAST ON TILE EDGES**: the coast's pieces stand on their full ground (`VD_DEBUG_PIECE_STATE=1/2`,
   `film90/far_s_c154*`), but `examples/coast_tiles.rs` finds 5 849 km of coast on a solved 128 m tile's edge facing an
   unsolved sea tile (the solved land against the 8 km rows' sea: a straight 64 km line; 3 955 unsolved tiles beside solved
   ones, 5 with land). RULED B415: THE COAST'S RING solved by the advance (every tile beside a land or shallow one,
   `fine_source::ahead_begin`).
4. **THE CLOUDS' FAR FIELD AGAINST THE NEAR MARCH** (2 000 → 700 km): past a footprint of the shape's repeat the far field
   draws the place's cover as an unresolved veil (C5's two-state mean); nearer, the shape noise resolves the cumulus, and over
   the sea the resolved clouds hold less light than the veil (0:58 against 1:06). OPEN: the near field's realized cloud
   fraction against the cover share, measured next in the clouds.
5. **THE VALLEYS' OPEN GROUND** (37–11 km): the valley floors drawn open (the river's ground) with hard edges and round lobes
   between the nodes — the far canopy's family (1), judged again after it.
6. **THE TREES' HANDOVER** (3 → 0.5 km): the speckle resolves into single crowns with the open streaks in place, the colour
   greening as the haze thins — no pop seen.

## 19. The far canopy's cure: the flats routed by the coarser surface and the side rows (2026-12-19, rulings B414–B415 benched)

All on the stored home planet with the cluster down, `examples/canopy_levels.rs` (`VD_BENCH_SUBCELL=1` for the variants; the
plain NegZ 124 56 with all 64 16 m tiles, the mountain NegY 134 14), the 128 m law against the 16 m law folded to the same cells
(B227), the crowns:

1. **COAST RING DONE.** The advance solved 5 136 tiles beside land and shallow ones (56 196 → 61 332 stored 128 m tiles);
   `examples/coast_tiles.rs`: coast on a stored tile's edge facing an unsolved sea tile **5 849 km → 0 km** (no unsolved tile
   beside a stored one holds land).
2. **BARNES' FLAT ROUTING REFUSED.** Read per run-on window (`patches/flat_routing.patch`, archived), each 16 m tile found its own
   outlets on a flat far wider than its window: the plain's fold showed the 16 m tiles' SQUARES and radial FANS (B233). The
   flats are the 8 km world's dead-flat filled plains (B114/B343's registered deposit defect), wider than any window.
3. **THE TIE BY THE COARSER SURFACE (adopted, `fine::runon::TIE_BY_COARSE`).** A quarter-metre tie is a slope under the heights'
   quantum; the coarser level's mean surface (each 8 × 8 block's mean read bilinearly, `coarse_surface`) is that slope and the
   same on every window. The plain's 16 m fold 0.504 → 0.730; no fan; a level flat on a level surface still keeps its own rain.
4. **THE 16 m HALO 256 (adopted, `runon::HALO_FINE`).** With the flats routed the plain's paths run kilometres and the window's
   64 cells cut them: the 16 m tiles' edge step (the mean |Δ crowns| of neighbours across an edge over the pairs beside it) 1.04
   before, 1.17 at 64, **1.05 at 256** — the area at which the law's crowns stand at their plateau (0.832 at 2⁷ cells, 0.836 at
   2⁸). The 128 m level keeps 64 (the shard's fold; its rows saturate within 32 cells).
5. **THE SUB-CELL VARIANTS** (the research note §4 B2), trees, with the flats routed ((c) adopted here, REPLACED by §20's measured areas):

   | variant | plain 128 m (fold 0.730) | RMS | corr | mountain (fold 0.595) | RMS |
   |---|---|---|---|---|---|
   | (a) the outlet's area ×64 (today) | 0.832 | 0.155 | +0.58 | 0.621 | 0.235 |
   | (b) the network law β 0.43 (the drainage expectation) | 0.572 | 0.190 | +0.74 | 0.581 | 0.218 |
   | **(c) the side rows** | **0.781** | **0.088** | **+0.81** | 0.610 | 0.232 |
   | (d) (c) + the steady hillslope soil | = (c) | | | = (c) | |
   | (e) the two-regime set β 0.43 / 0.5 | 0.751 | 0.109 | +0.48 | 0.603 | 0.227 |

   (d) = (c): the read-back rates are 0–1.3 m/Myr, so `h₀·ln(P₀/e)` stands past the grasses' root depth everywhere (the soil
   matters only past ~52 m/Myr). B1: the channel head 26–82 cells, so the two-regime's valley share is ~1 % and β does not show.
   B0 (the fold's own quantile set): under the 128 m cells draining only themselves the 16 m areas stand 12 / 37 / 41 / 9 % in
   1, 2–3, 4–7, 8 cells (plain) and 16 / 34 / 36 / 12 % (mountain) — the side rows' 12.5 / 25 / 50 / 12.5 %. **ADOPTED (c)**
   (`plants::field::side_rows`, the game's `SubCell::Rows`): the 128 m plane, the far words' and far canopy's classes, the
   client's coarse grounds. The drainage expectation (b), named by B414, measured worse once the flats were routed (−0.16).
6. **THE GAME'S DEFAULTS AFTER (3)–(5)**: the plain 0.781 against 0.732, RMS 0.087 (before: 0.832 against 0.504, RMS 0.347); the
   mountain 0.610 against 0.595. `PLANTS_VERSION` 4 (the 16 m plants made again on demand), `FAR_WORDS_VERSION` 2 (the pass
   `examples/far_words.rs` over every stored tile); no tile solved again (the 128 m level's crowns 0.832 with and without the
   tie: its stored run-on classes stand).
7. **THE MOUNTAIN'S BARE ROCK PLACEMENT (OPEN here; ANSWERED in §20 item 3).** The mean holds (0.212 against the fold's 0.215) but RMS 0.307 a cell: the 128 m
   level lays its node's landslide share on whole cells (the lowest potentials), the 16 m level spreads it within them; the
   128 m crowns' spread 0.28 against the fold's 0.14 (own cells −0.22, channels +0.13). Its sub-cell law (the share of a cell's
   16 m potentials under the node's threshold) is the next bench.
8. **THE FIRST FILM ON THE CURE (`orbit155`, `orbit155c9` in the scratch folder) — STARVED, NOT JUDGED.** The far words pass
   (version 2) wrote all 56 692 tiles (0 refused, 3.7 GB, 4.6 h). The descent then ran with the swap at 1.8 → 14 GB (frames
   0.4–1.0 s against the previous film's 0.07–0.28 s): `PLANTS_VERSION` 4 left every stored plants record stale, so the shard made
   them again one at a time during the flight (the client held 0–3 plant tiles against 42–47 before; the trees' stand-in drawn),
   beside another program's 7.7 GB. **THE PLANTS AHEAD** (`examples/plants_ahead.rs`): with the cluster down, every finished 16 m
   tile within the trees' reach of a flight's views gets its record by the shard's own code under the shard's own key — VERIFIED
   byte for byte against the six records the shard made in the flight (14 of 14 the same bytes; ~28 s a record on all cores).
   Run for the 81 finished tiles within 32 km of the stand (67 made, 14 kept, 1 628 s), then the descent filmed again
   (`orbit156`, `film156/descent_orbit_to_stand_b415.mp4`): 44–49 plant tiles held (orbit153 42–47), no forget, frames as
   orbit153's (33 ms median above 4 000 km, 255–267 ms to 100 km, 189 ms on the ground); `tools/colour_steps.py`: NO STEP ABOVE THE
   LANDING (every step flagged at 132 s or later: the dive through the crowns and the stand's turn — as orbit153). THE LOOK: under
   60 km the mountain stand reads as before (the cure moves a mountain's crowns 0.621 → 0.610); the far lowland at 1 500 and 600 km
   no longer reads uniform grey-green over a patchy near band — the open and forested mosaic the near rungs draw now stands at
   every distance (`film156/lowland_before_after.jpg`). The filled flats (B114/B343's registered deposit defect) read there as open
   ground with the flats' own outlines, now seen from afar as they were near.
9. **FOUND IN THE STARVED FILMS — A FAR PLANET FORGOTTEN AT A LONG FRAME (a client defect, registered).** At a frame of 0.4–0.9 s
   the delivered scene held one row of 26 (`realm_windows.blended` 1) and the desert world's row lapsed past the grace (the
   interpolation buffer, ~0.1–0.15 s): its ladder was forgotten (`ladders_forgotten` 0 → 4 → 8, at 4 539 / 3 250 km and again at
   ~1 600 km), every placement moved (874–1 334) and that frame drew the planet DARK or BLACK without the star (the sun's disc
   read 1.74° for a frame); the eye's adaptation then overexposed the next frame to WHITE. Never in `orbit153` (no forget, no
   frame over 0.3 s above the landing). The grace is a time while a starved client's frames are longer than it: the cure is
   owed (a row lapses by the scenes delivered, not by the clock alone; a frame with an incomplete scene draws the last whole one).
10. **THE CLOUDS' FAR/NEAR SWITCH MEASURED (`VD_CLOUDS_DEBUG=9`, the near field forced at every height; its cause and cure: the
    clouds note `2026-12-19/clouds_far_near_switch.md`, its last section, 2026-12-22).** At the same places
    and heights the far field draws broad bright decks over the sea where the near field draws sparse cumulus speckle (3 000 /
    2 000 / 1 600 km); between 1 600 and 900 km the decks fade out as the near field takes over — the cover the eye sees changes
    in the descent. (`film155/clouds_switch_sheet.jpg`: the previous film, this one, the near field forced.) The two fields'
    mean cover and brightness must agree at the hand-over; the cause (the parent field's cover against the cover map's, or the
    near march's sub-pixel cumulus from afar) is the next clouds bench.
11. **THE 1:51–1:54 FRONT (its cause and cure: §20) (ruling B416: "still a wave change instead of blending through")** — `film156` 106 → 81 km, rungs
    8–12 over the dissected uplands south of the stand: the pale dendritic network §17 traced to the canopy law appears as rung 8's
    edge sweeps outward. RULED OUT (2026-12-20, `examples/wet_marks.rs` on the stand's 25 128 m tiles): the 128 m wet marks are
    the channels' WIDTHS (82–86 % of cells dry, 10–21 % 1–5/255, ≤ 0.8 % 26–127; whole marks only on lakes and the sea), so
    the river's ground is 0.5–0.8 % of a land tile — no whole-cell river; the canopy law holds no saturation term. OPEN, NEXT
    when the clouds' step allows: the client's 128 m plane against its 16 m fold on a dissected-uplands tile with all 64 16 m
    tiles, the channel cells apart (the side rows give every row of a channel cell its outlet's inflow, where at 16 m one row
    carries it — the bench reported the channel cells +0.35 crowns before the rows), with pictures of both and of the probe's
    rung code at the front.

## 20. The rung 8/9 wave's two carriers and their cure (2026-12-22, ruling B419; the owner: "Ok, go with this plan", "Proceed")

All on a copy of the home planet's store, `examples/canopy_levels.rs` (`VD_BENCH_ROCK_SUBCELL=1`, `VD_BENCH_SUBCELL=1`) on eight 128 m
tiles that hold all their 64 16 m tiles: a rocky range (NegY 134 14, beside the place under the films of §17), four of hills
(NegY 141 7, 141 8, 142 7, 142 8), dry hills (NegZ 11 135) and two of a plain (NegZ 123 56, 124 56). The measure is what the eye sees at
the ring: rung 8 draws the 256 m cells of the words, rung 9 their fold to 512 m; THE RING'S CHANGE is the difference of the two at the
same place, RMS over the tile. The 16 m ground's own fold changes there too (true fine detail that comes in); a change above that one
is a front the law drew.

1. **CARRIER A — THE BARE ROCK ON THE CREST LINES.** A node's share of the landslides' rock (B375) was laid on WHOLE 128 m cells, the
   lowest soil potentials first. So every crest of a range stood as an unbroken line of bare cells with no tree on it, a bright net
   that rung 8 resolved and rung 9 averaged away. At 16 m the same share stands inside the cells, a little in most of them.
2. **CARRIER B — THE TREES ON THE VALLEY LINES.** §19 item 5's side rows gave EACH of a 128 m cell's eight rows the outlet's whole
   inflow. So every valley read wet and wooded over its whole 128 m width: a dark net on hills and in open dry country. At 16 m one cell
   in eight carries the valley's water. §17's answer read this net from its other side (pale lines); its cause was not the channels'
   open banks, which are 0.5–0.8 % of a land tile (§19 item 11).
3. **THE LAW OF A — THE CHANGE OF SUPPORT** (`plants::placing`). Geostatistics' discrete Gaussian model gives the share of a block's points
   that stand under a line when only the block's own value is known. With `q` the rank of the cell's potential in its node, `e` the
   node's share and `r` the correlation of the cell's rank with its 16 m cells': `s(q) = Φ((Φ⁻¹(e) − r·Φ⁻¹(q)) / √(1 − r²))`. The node's
   mean stays `e` for every `r`; `r = 1` is the finest level's own rule. `r` is MEASURED on the tile with the most rock: 0.10 at 128 m,
   0.00 at the far copies' 512 m (the tiles with little rock read 0–0.20 and 0). The cell's crowns stand on the soil the rock leaves (the
   product; the lesser rule kept the trees of a cell whole while they fitted, which the 16 m ground does not do).
4. **THE LAW OF B — THE AREAS UNDER A COARSE CELL, MEASURED** (`plants::sub_areas`). The 16 m law read at eight equal shares of the areas
   that the 16 m cells under a coarse cell really hold. Two numbers without a unit choose the row of the table: the coarse cell's own
   upslope area in cells (12 classes) and its ground's slope (12 classes, an octave each down to 1/8 192), read between the classes. ON
   GROUND STEEPER THAN ABOUT 1/64 (the heights' quarter metre over a 16 m cell) THE WATER GATHERS: one cell in eight carries the
   valley's water, the others drain 4–60 cells of hillslope. ON GENTLER GROUND the routing by the coarser surface spreads it, and on a
   flat plain it stops (item 12). A far copy has a table of its own, on the 512 m cells' own area and slope (item 8). MEASURED on all 66
   tiles of 128 m whose own and whose neighbours' 16 m tiles are solved (16 neighbourhoods; the first table stood on the eight tiles
   below and read flat plains 0.05–0.18 too high). JUDGED WITHOUT ITSELF: a tile read with a table made without its neighbourhood gives
   its crowns within 0.018 of its own 16 m cells' on average (0.047 RMS over its classes); the seventeen flat tiles 0.030 (0.057).
   GENERIC: no number of a planet stands in the tables; the routing, the heights' step and the two levels are the same on every body.
5. **THE TREES, BEFORE AND AFTER** (the share of the ground under crowns; the change at the ring, RMS):

   | tile | its 16 m cells | before | now | ring before | ring now | the 16 m ground's own |
   |---|---|---|---|---|---|---|
   | NegY 134 14, the rocky range | 0.595 | 0.610 | 0.576 | 0.142 | 0.020 | 0.033 |
   | NegY 141 7, hills | 0.451 | 0.598 | 0.456 | 0.107 | 0.061 | 0.076 |
   | NegY 141 8, hills | 0.427 | 0.627 | 0.444 | 0.100 | 0.059 | 0.082 |
   | NegY 142 7, hills | 0.471 | 0.589 | 0.495 | 0.109 | 0.079 | 0.083 |
   | NegY 142 8, hills | 0.495 | 0.607 | 0.512 | 0.103 | 0.077 | 0.083 |
   | NegZ 11 135, dry hills | 0.180 | 0.285 | 0.190 | 0.152 | 0.078 | 0.083 |
   | NegZ 123 56, a plain | 0.744 | 0.787 | 0.733 | 0.034 | 0.033 | 0.039 |
   | NegZ 124 56, a plain | 0.732 | 0.781 | 0.721 | 0.041 | 0.037 | 0.043 |

   THE BARE ROCK of the range: 0.241 against its 16 m cells' 0.215 (before 0.212); the change at the ring 0.181–0.322 → 0.015–0.019 against
   the 16 m ground's own 0.037. So §19 item 7 (the mountain's bare rock) is answered by carrier A's law.
6. **IN THE GAME'S CODE.** `SubCell::Measured` is the default of the 128 m plane, the far words, the far canopy's classes and the client's
   coarse grounds; `SubCell::Rows` stays a bench's. `FAR_WORDS_VERSION` 3: the rows of version 2 are refused, so THE STORE'S PASS
   (`examples/far_words.rs`, the cluster down; item 9) runs before a shard of this build serves the store.
   THE CLIENT'S DISK names the law too now (`disk_cache`'s mark `far-words-<version>.mark`): a cache made under another version
   asks the wire again — the version §17 owed. The 128 m heights, the 16 m plants and the tiles' input words do not move.
7. **OWED:** the owner's look (the pair: item 11). The store's pass: done on the owner's word (item 9).
8. **THE STRAIGHT LINE FROM 1 600 km IS THE SAME LAW'S (2026-12-22; it answers §10's second bullet).** Where the client's row square ended
   (node 896 of the face NegY, 33.1° S 68.7° W to 36.3° S 68.1° W) the ground changed its tone along a straight line some 360 km long:
   brown and green patches on one side, an even green on the other. TWO CAUSES, both one place drawn from two waters:
   - **THE STORED FAR CANOPY WAS AN OLDER RULE'S.** Past the row square a texel draws the far canopy, inside it the tiles' words. The stored
     far canopy still held the side rows' fold: 0.52–0.56 of the ground under crowns where the tiles' words said 0.06–0.10. Now
     `examples/far_ground.rs` folds the tiles' words themselves, so both sides read ONE SOURCE; after the fold every column across the line
     is the same.
   - **THE FAR COPIES' WATER WAS COUNTED BY AN OLDER ROUTING.** A tile kept as far copies alone held run-on classes that its solve had counted
     BEFORE B414–B415: its flats gathered no water. So a copy read far fewer trees than the finished tile beside it: on 60 tiles of this
     plain 45.7 of 255 against 68.2 (−22.5).
   THE RULE: **EVERY LEVEL ROUTES AND READS ITS OWN GROUND** (`far_words::level_areas`). A finished tile's words read the areas its 128 m
   cells drain; a far copy's read the areas its 512 m cells drain, routed the same way over its neighbours' copies (64 cells = 32 km past
   its edge); the solve's old classes are no longer read. The 512 m table is MEASURED on the finished ground (`far_words --areas`): the
   16 m areas under the 512 m cells of 1 368 finished tiles with all their neighbours, every tenth over the whole planet — a table from
   the eight bench tiles alone read 4–9 of 255 too many trees on dry slopes. MEASURED (`far_words --compare`: the same tile read both ways,
   the trees of 255, the tiles with all eight neighbours): the plain round the line finished 89.1, copy 90.0 (81 tiles, rms 3.6; before
   −22.5, rms 24.9); every 60th finished tile of the planet 154.9 against 154.1 (62 tiles, rms 4.7). A copy solves nothing again: the
   classes stay in its record, unread. SMALLER, REGISTERED: a finished tile beside unsolved ground has its own routing cut at the edge,
   so the two readings differ more there (rms 12). ★ IN THE GAME (1 600 km over the plain, before and after the pass): the line at
   the square's edge is gone, the brown plain with its lakes and salt flats goes on across it. A SECOND, WEAKER FLAT LINE in the
   middle of the same picture stays (33.3–33.5° S from 59.5° to 51° W; its step was 6–10 levels of 255, now 0–7): it is the
   ground's own, the border of the folded belt and the basement 260–300 km inside the plate's edge, registered with the belts'
   width (B261).
9. **THE PASS'S PRICE NOW:** 70 541 tiles (16 439 finished, 54 102 far copies alone) on a copy of the store, 3.9 GB of rows (55 KB
  a tile), none unread or refused. The first 43 680 took 63 min with the law at every cell, the other 26 861 took 17 min through
  the tables on about twelve cores beside other work, so a whole pass is about half an hour (an estimate). `far_ground` after it:
  5.4 min (every tile's words folded, 9.99 MB). THE GAME'S OWN STORE TAKES THE ROWS FROM THE COPY (`far_words --take`, tried on a
  clone of it): 70 086 of 70 825 tiles' rows taken in 75 s, the other 739 computed there (92 s in all), then `far_ground` 4.8 min.
  DONE on the game's own store the same day (the owner: "Yes, now"): the same counts, 116 s and 5.2 min; 1 771 of 1 771 sampled rows are the store's own bytes by the committed code.
10. **THE SHRUBS' ZONE IN BLOCKS OF A KILOMETRE — FOUND UNDER THE NET, CURED (2026-12-22).** With the net gone the film showed a second,
   smaller change at the same front: the pale zones over the treeline, drawn from 512 m cells at rung 9, turned into blocks of about
   1 km at rung 8, and came back finer from the 16 m level on. (The film before had it too, under the net.) At rungs 7–8 the crowns' KIND
   (trees or shrubs) was read at the nearest material texel, 3.875 columns wide, while the 16 m word and, since B400, the far rungs
   decide it for each column from its own nodes and its own shares. NOW ONE RULE AT EVERY RUNG (`substance::material_map_at`,
   `ecotone::Field::l1_column` hands the trees and the shrubs apart; `VD_FAR_COLUMN_KIND=0` the before). The client alone; no data moves.
11. **IN THE GAME'S PICTURES** (the descent of §17, 136 → 70 km, the before on the game's store, the now on the copy): how strongly the
   ground is drawn as a net, the RMS of the luminance between 250 m and 2 km (of 255) over two places of forest hills 15 km wide:
   place 1 from 0.74 to 2.51 before, from 0.87 to 1.00 now; place 2 from 1.27 to 4.15 before, from 1.40 to 1.92 now; the mean of
   both 1.0 → 3.3 against 1.1 → 1.5, between 112 and 70 km. (Item 12's flat plains came after this film; the pictures over the
   last pass — the plain, the range, the hills — show no net either.)
12. **THE FLAT PLAINS: HOW FLAT A PLAIN IS DECIDES HOW FAR ITS 16 m WATER GOES (2026-12-22, found when the pictures of item 8 were checked).**
   On the dry plain NegY 119 14 the 16 m ground has trees on 0.233 of the ground; the side rows drew 0.799, the first (eight tiles')
   table 0.31. Seventeen of the 66 tiles are as flat (under 1/512: a 128 m cell rises less than the heights' quarter metre), and that
   table read each 0.05–0.18 too high, no two alike. THE CAUSE: where a whole 128 m block stands on one quarter-metre terrace, the
   surface that breaks the 16 m routing's ties is level too, and the water stops. So the flatter the plain, the sooner it stops: the
   geometric mean of the 16 m areas is 30 cells at 1/1 000 and 3.5 at 1/16 000. THE RULE (`sub_areas::ground_at`): a cell that rises less
   than the heights' step reads its slope on the level of eight times its cells, over one of them each way, and the tables hold the
   slope's octaves down to 1/8 192. The plain now draws 0.248. REFUTED ON THE WAY: one class for all flat ground (0.13 off on average on
   the seventeen, with the octaves 0.036; four ways to read the slope over kilometres are alike); breaking the 16 m ties by a second
   surface of 1 km blocks (the 16 m ground's own trees moved, 0.233 → 0.278 here and 0.432 → 0.622 on NegZ 18 11, and the law stood no
   nearer). ★ REGISTERED, THE FINEST LEVEL'S OWN LIMIT: on such plains the 16 m ground itself gathers less water than finer heights would
   give it, so its trees stand up to a third too few; its cure moves the forests near the eye, so the owner's word first.
13. **THE SHARD MAKES A TILE'S WORDS AS IT FINISHES IT (2026-12-22; B399: "the planet's shard computes them").** Until now the tool of item 6
   alone made them, so every tile a player's view solved after the tool's last run had none (6 239 on the home planet) and drew its
   far view by the older reading, a patch with straight edges at each newly visited place. The nine raw tiles that finish a tile finish
   the cells round it too, so the worker draws 72 cells more and reads the words' laws there (`fine::tile::FinishedRound`,
   `far_words::words_at_finish`, `fine_source::far_words_of`): the ring covers the run-on's 64 cells, the soil law's 65 and the coarser
   cells a flat cell's slope reads. The row does not depend on which tiles the shard holds or in which order it makes them, and a tile
   kept as far copies alone gets the words of its 128 m cells. PROVEN: the ring's cells are the neighbours' own finished cells, past a
   face's edge too (`fine::finish`'s test); on the stored planet 91 of 91 rows are the tool's own bytes. THE PRICE: the words of a
   tile that is all land take 1.0 s of one core on average and 1.5 s in a mountain forest, beside 0.07 s for the rest of the
   finish; a sea tile almost nothing. They read the law through the nodes' own tables (`plants::field::LawTables`, B379's); with
   the law itself at every cell it was 6.8 s, more than the solve — the same bytes on 1 092 of 1 092 stored rows. IN THE GAME
   (2026-12-22, a mountain forest nobody had visited, 76.3° S 76.5° E, 17 km up): 515 tiles finished live in the session and every
   one holds its row — the whole store has no finished tile and no far copy without words (70 950 rows), and the log no refusal;
   the picture shows no patch and no straight edge. All finishes together took 9 % of the solves' time (the machine at a load of
   about 200, the view whole 825 s after the login).
