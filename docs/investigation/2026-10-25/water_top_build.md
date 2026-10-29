# The water's own volume: the top surface (ruling B130 item 3; B99 step 4; B129) — the build plan

> **What this is.** The build plan of the one-volume model's TOP (`docs/investigation/2026-09-27/one_volume_design.md`
> §1.1–1.4; the revision `docs/investigation/2026-10-15/one_volume_revision.md` §3.11 item 4, ruled by B105), on the code
> of 2026-10-25 (branch `perf`, after part twelve). The water map, the lakes at their spill, the drowned floors, the deltas,
> the shores, the far water and the sea's look are built (B106–B123, B128); what stays of step 4 for the water is the
> water's OWN SURFACE: today the sea's sheet is one water triangle per wet ground triangle, on the floor's vertices raised
> to the level (`vd_client::chunks::sea_sheet_with`), so the water has no vertices of its own and no rung of its own, and
> its height (B129, the waves) has nothing to stand on. No ruling is asked: every part below is ruled (B105, B129, B130,
> W16, W18); the owner's look comes at the end of each visible step.

## 0. In one page

1. **THE TOP GAP.** Every cell of a box over a wet column gets `t = min(s, f)`: `s` its gap to the ground (today's byte),
   `f` its gap to the column's water level, both in 1/128 of a cell from the cell's exact centre radius
   (`Ladder::cell_radius_steps`) with the kernel's own shift and clamp. `t` is the gap to `max(ground, level)` — one
   signed distance to one surface, exact to the byte (the design §1.1). It is derived, never stored, never sent: no SL6
   ask. A dry box keeps `t = s`, so today's dry ground does not change by a byte.
2. **ONE EXTRACTOR ON THE TOP.** Today's extractor reads one sign byte; it runs unchanged on a box whose gap byte is `t`
   (the pattern the client already uses to seal hollows). So the ground and the water are ONE mesh: the shoreline's group
   has one vertex, and no sky can show between the water and the land (B20). The bed under the water is not extracted:
   the water is opaque by the depth law (B109), and its colour reads the floor's depth and paint at each water vertex.
3. **THE WET SHARE.** Each vertex carries the share of its group's crossed edges whose not-gas end is wet (`t < s`),
   counted over every crossed edge of the group, owned or not, so two chunks that share a vertex give it one share.
   A triangle whose three vertices are dry is the ground's (today's material, deferred); a triangle with a wet vertex is
   the water's (today's water material, forward), which blends toward the floor's paint and normal by the share — a soft
   shore one cell wide.
4. **THE COLUMN ASKS FOR ITS TOP.** A column's span reads `max(ground, level)` at its samples (the reader the descent's
   occlusion already uses, `ladder_view::column_water_top_m`), so the chunk that holds the water's surface is wanted, and
   over deep water the floor's chunks are not built at all (the design §1.3).
5. **THE MORPH ON THE TOP.** A finer piece's morph targets are read from its parent's TOP mesh, so water morphs onto the
   coarser rung's water and a dry vertex under a coarser lake's water morphs onto that water (W16: the finer refines the
   coarser). The far edge, the sink and the arrival ramp stay the ground's own rules.
6. **FLAT WATER, FEW TRIANGLES.** One quad a wet cell is 7 688 triangles an open-water piece; the deep, flat water folds
   at the builders' idle time by today's thinning (B127; the sheet's deep thinning, part ten). The design's flat merge
   (§1.4: blocks under the chord bound, the merge kept on the morph) follows if the counts need it.
7. **THEN THE WAVES' HEIGHT** (B129 item 1): the water's own vertices near the eye carry the plane waves' displacement
   (S5), its own slice, with the light through the crests.

## 1. The order (each step ends with numbers; visual checks often, heavy gates on the owner's word, B74)

| Step | What | Where | Check |
|---|---|---|---|
| T1 | The top gap and the top box (pure integers, Tier-A tests: a dry box is today's box byte for byte; a flat lake reads its level; a shore's cells) | `vd_recipe::cell`, `vd_terrain::lattice` | unit tests |
| T2 | The extractor's group of each vertex and the wet share (the share the same from both chunks at an edge and a seam) | `vd_terrain::extract` | unit tests; today's mesh unchanged |
| T3 | The client's build on the top behind `VD_WATER_TOP=1`: the levels per box column from the water map, the top mesh split into the ground's and the water's triangles, the water's attributes (depth, floor paint, wind, share), the parent's top mesh for the morph | `vd_client::chunks` | `chunk_bench` counts; G-WATERTIGHT (every wet top edge shared); G-FLAT (open water on its level) |
| T4 | The column's span on the top | `vd_client::ladder_view` | no water chunk missing (the probe's census); the floor chunks under deep water gone |
| T5 | The water material on the top's triangles: the share's blend to the floor | `ladder_fade.wgsl` | pictures from the side: a coast, a lake, a river mouth, a pocket (B76, B93) |
| T6 | Flat water folded (the idle thinning; the flat merge if needed) | `vd_client::thin` | vertex counts at the sea stand against part twelve |
| T7 | The flights: no flicker at a rung's change, no hole, no pop past the eye's rule (B16, B27); the frame's cost | flights, traces | the owner's look in the window |
| T8 | The switch's default on; the old sheet retired | — | the owner's word |

## 1b. T9 — the waves' height on the water's own vertices (slice S5; rulings B128, B129) — the design

The top gives the water its own vertices on the ground's lattice (one a cell of the rung; rung 0 near the eye at the sea
stand), so the height B129 waited for has something to stand on. Linear theory, as B128 rules ("the water's orbital motion,
no chop setting"):

1. **The profiles carry the motion.** Each band's profile is an inverse DFT already; its real part read at `s = x · d` is the
   component's elevation `P(s) = Σ a cos(k s − ω t + ψ)` and its imaginary part the quadrature `Q(s) = Σ a sin(…)`. The
   surface particle of deep-water linear waves stands at `x − d · w · A · Q(x · d)` horizontally and `w · A · P(x · d)` over the
   level (Phillips 1977; the same motion as a Gerstner wave with its steepness exactly the sea's own: no chop setting). The
   block gains the two channels beside the slope and the convergence (half floats, as S4 measured).
2. **A vertex sums only what its spacing can carry, by a rung-free rule (B16, B106, W16).** A band whose shortest wave is
   shorter than a few of the pixel's footprint at the vertex (its distance × the reference pixel's angle — never the rung) is
   left to the normals and the roughness, with a smooth weight across one octave; so a vertex of a finer rung and the vertex
   of the coarser rung under it carry the same displacement wherever both stand, and a rung's change moves nothing. The
   cells of a drawn rung span about two reference pixels (B124), so a kept band has at least four vertices a wave.
3. **The shore holds still by the breaking law.** A wave's height is bounded by its depth: `H ≤ 0.78 d` (McCowan 1894), so a
   component's amplitude stands under `0.39 d` at each vertex; at the waterline the depth is nought, the displacement nought,
   and the shore's vertex — shared with the ground's triangles — never leaves its place (the mesh stays watertight).
4. **Normals and foam at the rest point.** The fragment reads the profiles at the vertex's REST position (carried beside the
   displaced one), so the slopes, the convergence and the whitecaps read the same water particle the vertex moved.
5. **Motion.** The prepass's previous position is the same sum at the previous frame's clock, so the reconstruction (T2/T3)
   sees every wave's own motion; the piece's bounds grow by its largest amplitude.
6. **Cost.** The sum runs only for vertices whose footprint keeps a band (near the eye); farther vertices skip it in one test.
   MEASURED before landing: the sea stand's vertex work against the top without the height.

Checks: the unit tests (the profiles' two channels against the 64-bit sum; a vertex's displacement continuous across a
rung's change; nought at depth nought); pictures at the windy sea (6–8 m/s, `water_bench windy`) and the sea stand from 5,
30 and 300 m; a flight across the rung changes over the sea; the owner's look.

## 2. What stays as ruled

W16 (one shape at every distance: the top at every rung from the same water map), W18 (the water on the ground's own
lattice: the top's cells ARE the ground's cells), B16 (no flicker between rungs), B20 (no hole between the water and the
land), B105 Q1 (b) and Q2 (the water map from the shard; every standing water's points under its level are outlets), B109
(the water opaque by the depth law), B127 (the thinning keeps seams and quarter lines), SL10 (one generator; the top a
function of the cells and the shipped map), HR5 (Tier-A at 100 %).

## 3. Risks, stated

- **The shore's look.** A shore cell drawn by the water material blending to the floor's paint is a new look; it is judged
  in pictures from the side and in the window, never top-down (B93).
- **A thin film.** Where the level stands a hair over the ground, `t < s` marks the top wet though the water is a film;
  the share's blend shows it as ground paint with a wet sheen. G-FLAT reads it.
- **The far rungs.** From rung 13 the level comes from the far list and the coast mask (`WaterReader`); the top there is
  the same rule, measured at the rung pictures' stands (2026-10-19) against today's.
- **The cost.** A wet box costs one more box of bytes while it builds (512 KiB, transient); the floor chunks under deep
  water are no longer built, which should repay it. Both are measured.

## 4. Progress

- **2026-10-25, T1–T4 built behind `VD_WATER_TOP=1`** (off by default; nothing changes without it): the kernel's top gap
  (`vd_recipe::cell::top_gap_code`) and the top box (`vd_terrain::lattice::top_box`, `water_level`); the extractor's
  wet share and the top's extraction (`vd_terrain::extract::{wet_share, extract_top}`, today's mesh byte for byte on a
  dry box); the span of a column's top (`vd_terrain::digest::surface_column_top`, `vd_client::ladder_view` on the
  switch); the client's build on the top (`vd_client::top`: the box's levels from the sheet's reader, the split into the
  ground's dry triangles and the water's sheet on the top's own vertices with its depth from the box's own floor, its
  floor's paint by the box's own slope, its wind and its share; the parent meshes on the top, so the morph lands on the
  coarser rung's water); the water's colour giving way to the floor's paint by the share (`ladder_fade.wgsl`). Tests: the
  top gap, the top box, the top's mesh and shares (a flat level over a slope: every wet vertex ON the level, the dry
  ones the ground's own), the top's span, the split on a real piece; clippy clean on the four crates.
- **A risk found by the split's test:** a column stated DRY beside a wet one whose ground stands under the wet one's
  level gets a vertical face of water between them (the top is exact). The shard's connection search never states that
  on its raster (a dry cell under a wet neighbour's level is reached and wet), but the box's columns read the water
  where the rung's cells fall, and a far rung's reader (the 8 km rules) may; the pictures and flights look for it.
- **2026-10-25, the first pictures and the bench (client `w1`, the reconstruction off, the one geometry pass on; the sea,
  the windy sea, the basin, the walker; top off against on).** The pictures from far agree (pixels over 2 levels: the sea
  0.010 %, the windy sea 0.005 %, the sun's sea 0.183 %, the basin 2.5 % all of the waves' seed at ≤ 4 levels; the walker 0,
  no water in its frame). TWO DEFECTS FOUND AND CURED:
  1. **The span asked the floor's margin under the water.** The top's span (T4) gave every sample the ground's bound and
     its field's step read across the top, so a flat sea asked the floor's slices too. Cured: a sample whose water stands
     over its ground is the water's level, exact, and asks no margin; a dry one keeps the ground's bound, its field's step
     read on the ground alone (`vd_terrain::digest::surface_column_top`; the span reads a bound per sample).
  2. **The shore's vertex stood up the slope.** The extractor's one vertex of a shore group is the average of its
     crossings, wet and dry, so it stood up to half a cell over the level, and the triangles between it and the dry ground
     drew as water fading to the floor's paint: the waterline 2–3 pixels up the hills' foot at 2.8 km (the sea stand turned
     to its coast, rungs 3–4). Cured: a shore group's vertex stands ON THE WATERLINE — where the ground's gap at the
     level's height changes sign along the group's four edges, the exact average of those meetings at the level
     (`vd_terrain::extract::shore_vertex`; the tests: the synthetic shore's vertex on the level and within a quantum of the
     true meeting, `None` at a corner prism, high in the air, and over open water). The split follows: a triangle with a
     dry vertex is the ground's, one whose three vertices are wet or on the waterline the water's (a quad around a wet
     crossing is always the water's) — so the ground is drawn by the ground's own material down to the waterline, and the
     water is flat to it.
- **The instruments counted a piece of open water as empty** (the lane's `empty_chunks` and hole census, the bench's
  empty pieces read the ground's triangles alone; under the top a piece of open water holds only the water's). Cured: a
  piece is empty when it draws neither. **The bench at the sea stand** (`chunk_bench`, the login's recording, 5 workers;
  the vertices the ground's and the water's): top off 3 982 pieces, 929 empty, 20.9 M vertices, 35.6 s; top on 2 654
  pieces, 121 empty (rungs 3–6, the coast's dry samples' margin), 16.9 M vertices, 23.8 s. The top's water goes through
  part ten's deep-sea thinning as the sheet did (T6 needs no new code so far).
- **2026-10-26, a lake from over its water** (the 2.5 km-deep spilling lake of 34 311 km², its level 2 760 m, inside a dry
  basin under the sea's level; `planet_stand lakes`, the stands by `water_bench sides`). FIRST NO LAKE AT ALL, IN EITHER PATH:
  the shard had not solved the lake's 128 m tiles (the far lake list of this store is empty — B116's list waits for every
  lake's tiles, 2–3 hours of the shard's background work that the short runs never give it), and with other programs on ten
  of the fourteen cores the lowest-priority solve threads (B117) took 180–320 s a tile instead of 5–8 s. With the cores free
  and the tiles warmed: 200 m over the water near its west shore, top off → on: 15.36 → 10.44 M vertices, 4 697 → 3 022 pieces
  drawn, the view complete in 40 s (never with the top off); the pictures past 2 levels 0.116 % (600 m up: 0.054 %, 13.0 →
  9.7 M vertices), the shores, the beach band and the island drawn alike; no face of water where the lake meets the dry floor.
- **2026-10-26, T7's first try: the moving-eye gate (`terrain_moving_eye`, `VD_WATER_TOP=1 VD_DEFERRED=1 VD_PREPASS=1`)
  NEVER REACHED ITS LEGS.** The test solved the home planet itself in 3 613 s; its cluster's home shard solved it again in
  8 177 s (beside the far planets' solves, the solve threads at their lowest priority under B117); the far planets
  `Planet(17313999383825979787)` and the desert world `Planet(17782101822166660494)` had not landed after the wait's
  9 000 s (`vd_bins::pixel::SOLVE_DEADLINE`), so the walk stopped there (12 622 s in all). Not the top's failure: no leg
  flew. Neither far planet is solved in the dev cluster's store either (their stores 1.5 MB), so the gate's rule "every
  surfaced realm in the window holds its artifact whole" (B19, B28) costs more than its deadline on generator 28 on this
  machine. T7 is still owed; the way to fly it (a longer wait, or the far planets solved once and the gate's stores taken
  from them) is the owner's choice.
- **2026-10-26, T9: the waves' height on the top's own vertices (slice S5; B128, B129), behind `VD_WAVE_HEIGHT=1` (with
  `VD_WATER_TOP=1`; `vd_client::top::height_on`).** Built as §1b: the motion rows (each band's height and motion profiles at
  this frame's second and the frame before's, `vd_client::waves`), one `sea_motion` in both vertex stages walking the
  directions once for both seconds (the picture's pass reads the first: the same arithmetic as the prepass, which its equal
  depth test needs), the shore held by McCowan's 0.78, the fragment at the rest place, the piece's culling box grown by the
  motion's term-by-term bound (`waves::motion_reach_m`), and the sheet's idle thinning locks every vertex the waves move by
  more than the fold's own tolerance (`waves::sea_motion_m` against a sixteenth of a cell: under 7 m/s rungs 0–4 keep every
  vertex, so no folded triangle draws a wave flat). TWO DEFECTS OF THE FIRST RUN: `set` is a reserved word in WGSL (the sea's
  pipelines failed, no sea drawn) — renamed; the windy stand "10 m up" stood 27 m UNDER the sea (the overlay's height reads
  the recipe's own relief) — the stands now from the sea's radius (body radius + 3 660 m). MEASURED (the windy sea, 7 m/s,
  the waves' clock held, 1284 × 720): summed out to the longest band's footprint (~300 km), every band, three times a frame,
  the frame 33.8 → 65.1 ms at 10 m over the water. CURED: (1) THE LEAST MOTION DRAWN (`waves::MOTION_FLOOR_PIXELS`): a band
  adds to a vertex only while six of its σ pass a quarter of the screen's pixel at the vertex's distance, fading in to a
  half; past the whole sea's σ (Pierson & Moskowitz's closed integral) no sum at all; (2) one walk for both seconds;
  (3) the frame before's profiles read only for a band whose motion changes by more than the least drawn since then. THE
  SWEEP (10 m / 3 m over the water; no height 20.1 / 19.4 ms): the least motion at 1/16 px 33.0 / 31.8 ms, 1/4 px 28.6 /
  27.5, 1/2 px 26.2 / 25.0, 1 px 23.8 / 23.3; against 1/16 the quarter's picture past 4 levels on 0.07 / 0.06 % of its
  pixels (a fine noise over the middle sea: no ring, no shape); the live clock adds 0.2–0.5 ms (the frame before's reads).
  CONFIRMED on the final build: the top alone draws the old sheet's picture at its cost (20.1 ms, 0.009 % past 2 levels);
  with the height 29.5 ms. THE PICTURE: near the eye the swells rise and fall, the troughs deeper; the horizon stays a line
  (a 1 m sea at 6 km is a tenth of a pixel). OPEN: the height's cost (+9 ms at a low windy sea) keeps it off by default —
  the next cure is the vertex's own sum (each band's strongest directions in the vertex stage, the rest in the normals,
  measured against the look); the flights (T7) and the owner's look (T8).
- **2026-10-28, RULING B157: the waves read the season's wind, and the vertex's own sum measured.** The waves' wind is the
  season's (`sea_wind_reader(wind, season)`; the season read once a frame by the terrain, `vd_client::season`) and a water
  piece waits for its season as it waits for its wind (`waits_for_season`) — on BOTH paths: the top path had never waited
  for the wind (a piece built before it kept a calm sea for good), now it marks the piece dry and builds it again. A
  DEFECT OF THE WAIT FOUND AND CURED: the lane asks a waiting piece again only when its realm's artifact changes, so pieces
  built before the season was read stood without their sea for good (from orbit a pale veil over the sea, bounded by the
  pieces' edges, different from run to run); a season read now forgets the realm's waiting marks
  (`ChunkLane::set_season_step`). THE VERTEX'S OWN SUM: a fixed share of each band's spread (strongest directions first,
  `VD_WAVE_VERTEX_KEEP`, now gone) was MEASURED lossy — at 0.8 of the spread 40.5 % of the pixels past 2 levels against
  every direction (0.6: 42.1 %, 0.4: 44.7 %), for 4.6–7.4 ms. Built instead: THE LEAST MOTION DRAWN, DIRECTION BY DIRECTION
  (`waves::MOTION_REST`, both vertex stages): a vertex stops once the directions it has not read move it by under half the
  least motion drawn (their `σ` the band's over the spread's share left). The motion test's worst dropped motion 0.114 →
  0.149 of a pixel (at the whole floor 0.248: at the bound, refused). MEASURED (the windy sea 10 m up, 1284 × 720, the
  waves' clock held, two runs each): against every direction 0.18 % of the pixels past 2 levels and 0.065 % past 4 (a
  repeat of one run: 0.002 % past 2); GPU frame, top alone 22.3 / 20.3 ms, with the height 31.2 / 30.3 ms (every
  direction 31.9) — the cut saves about a millisecond, since near the eye every direction is seen; at 100 m 24.3 → 31.7 ms.
  The height's price stays +7–10 ms at a low windy sea.
- **2026-10-28, T7 FLOWN BY THE GLIDES; T8 HELD — THE TOP'S FAR RUNGS DRAW SEA AS LAND.** The hull flight
  (`fast_flight fly`) could not fly the sea: a hull planted 1 000 m over the sunlit sea was never boarded (the walk to its
  berth never reached the hull's realm; not chased). Built instead: `fast_flight glide` — the logged-in eye along its
  level facing at a share of the stick, sampled and recorded as the flight's coast. Flown 30 m over the sunlit sea for
  20 s at ~300 m/s (share 0.6) and ~1 400 m/s (share 1.0), the old sheet against the top with the height (the waves'
  clock live): NO HOLE COLUMN on the top's glides (one on the old sheet's at 1 400 m/s); THE POP DETECTOR IS BLIND TO THE WATER — the
  probe marks no water of the top (0 pixels judged) and the old sheet's 893 / 906 pixels past the floor are the sea floor's
  piece walls under the water, which the picture never shows; judged instead on the pictures (27 consecutive pairs each,
  the rows under the horizon): past 13 levels 4 088 → 4 005 pixels a pair at 300 m/s and 3 013 → 2 856 at 1 400 m/s, the
  worst pair 7 406 → 4 995 and 7 421 → 5 165, the fullest 16-pixel block 19–20 % in all (the moving waves' glitter, no
  patch). THE COST on the window's path (the reconstruction at 0.67 and the one geometry pass, 1284 × 720 rendered): the
  top alone 22.3 ms at 10 m and 26.5 ms at 100 m over the windy sea, with the height 32.0 and 33.7 ms — the prepass
  2.3 → 7.0 ms and the picture's pass 8.9 → 14.1 ms, each summing the motion (the capture's own reference path, no
  prepass and a heavier main pass: 33.9 → 43.2 ms). THE DEFAULT HELD: switched on, the orbit's picture from 8 000 km
  changed on 4.4 % of its pixels past 8 levels — the top draws a coast's shallow sea (its drowned valleys, hundreds of
  kilometres) as land where the old sheet draws sea, and looked at from 400 km and 60 km straight down BOTH paths draw it
  as sea: the top's far rungs (13–15) break W16. The top stays behind `VD_WATER_TOP=1` (the height comes with it, off by
  `VD_WAVE_HEIGHT=0`) until the cause is found and cured (DEFERRED, the top's interim (1c)). The thinning's test states
  both seas (a calm one thins; a 5 m/s one at 4 m cells keeps every vertex exactly when the height is on). OWED: (1c),
  one motion sum a vertex for both passes, the probe's water kind, the old sheet's retirement and the owner's look.
- **2026-10-29, RULING B158: THE FAR COAST CURED, THE TOP AND THE HEIGHT ON BY DEFAULT.** THE CAUSE MEASURED (a login's
  parts recorded 8 000 km over the sunlit sea, `chunk_bench --draw-census` with the sheet's area): the extractor's share
  (`vd_terrain::extract::wet_share`) reads an edge wet only where its top's code stands under its ground's (`t < s`), and on
  a shelf shallower than a gap step — 128 m at rung 14, 256 m at rung 15 — the two codes tie, so the top drew 8.6 % less
  sea than the old sheet at rung 14 (11 million km²), 8.2 % at rung 15 and 1.8 % at rung 13: the old sheet's W18 rule
  (a vertex's side is its columns' word, the true ground deciding within two steps of the level) had never reached the
  top. THE CURE (`vd_client::top::top_of`): each box column's side by that rule (`column_under`: the box's ground more
  than two steps from the level decides, else the rung's field; a ground under or over the whole box by the box's edge),
  a dry column's water dropped, and the extractor reading its share and its waterline against `share_box` — the ground,
  a step over the top wherever a wet column's codes tie (`max(s, t + 1)`), so nothing but the ties moves. MEASURED after:
  the drawn sea within 0.5 / 0.5 / 0.6 % of the old sheet's at rungs 14 / 15 / 13 (the sea on 190 of rung 14's pieces, as
  the old sheet's); the orbit's picture 4.4 → 1.4 % of its pixels past 8 levels of the old sheet's (the drowned valleys
  back); from 400 km the old sheet's rectangular islands gone and the uncured top's swollen land back to the old outline;
  at the windy sea 10 m up 0.004 % of the pixels past 2 levels (the near rungs' steps are centimetres). Tests:
  `a_columns_side_is_its_own_word`, `a_wet_columns_ties_read_wet` (on a real piece whose top ties its ground on every
  cell: every vertex dry against the ground, the wet columns' crossings wet against the share box, the same mesh).
  THEN THE DEFAULTS: `VD_WATER_TOP=0` and `VD_WAVE_HEIGHT=0` turn them off for a run; the client's suite 460 of 460.
- **2026-10-29, B158: ONE MOTION SUM A VERTEX — THE SIMPLE FORM MEASURED AND REFUSED.** Built: one motion buffer every
  material binds (binding 105, 2 M slots of a `vec4`, 32 MB), a run of slots leased to each sheet whose rung starts within
  the distance its strongest wind's waves move a vertex visibly (a slot attribute on each vertex, freed with the sheet's
  entity), the prepass's vertex stage writing each slotted vertex's motion now (wgpu's vertex-stage storage writes, which
  Metal offers) and the picture's pass of a view with a depth prepass reading it back (`MOTION_WRITE`, `MOTION_READ`;
  without a prepass the picture summed its own). It ran clean on every path, the bench path's picture within 0.002 % past
  2 levels. MEASURED (the windy sea; the window's path; the GPU's frame, the prepass, the picture's pass): 10 m 32.0 /
  7.0 / 14.1 → 43.5 / 18.7 / 13.7 ms, 100 m 33.7 / 6.3 / 16.1 → 44.4 / 16.8 / 16.2 ms — a vertex stage that stores is far
  dearer on this GPU, and the slots were all held (2 095 632 of 2 097 152, 1 191 sheets refused) by the coarse sheets that
  land first at a login, so the near pieces that do the work summed their own. Refused and taken out (its patch kept
  outside the repo). THE COMPUTE FORM's price is in DEFERRED (the owner's word owed): at most one of the two sums back
  (~+5 ms of the height's ~+10), a slot for every moving vertex — more than 2 M at the windy sea — and a placement table
  each frame.
