# The rock beds' stripes and the far view's straight divisions (ruling B246)

Status: diagnosis done; two cures built behind bench switches (the structure interim, the far fold's preview), the rest
named with their prices. Renders in
`~/Downloads/voxeldust_stripes_far_2026-11-12/` (outside the repo). Every finding below was read in the game's own drawing
(the window's path: the reconstruction at 0.67, the one geometry pass, the ground library `built29`, the clouds on and held),
toggled by the switch named, at the same pose and light.

Marks: [S] read at source (in this study or the one named); [C] read in this repository's code; [M] from memory, not
re-read; [A] an estimate.

---

## 1. What the owner saw, and what each part is

| Seen | Cause (code path) | Shown by |
|---|---|---|
| Horizontal light/dark bands of one thickness on every mountain (1 km, 10 km), a straight bed contact across a slope (120 m) | **S1, the drawn beds**: each pixel's rock is the bed its height cuts, beds at FIXED RADII 138 m apart (`vd_terrain::fine::refine::BedLaw`, `vd_client::substance::BedTable`, `ladder_fade.wesl` `bed_slot` / `bed_rock`), one of the province's four rocks per bed (`BedLaw::slot`, two seed draws) — on every province, the crystalline basement included [C] | `VD_ROCK_BEDS=0`: the colour bands vanish |
| The ground itself stepped into horizontal ledges and benches along the bands | **S2, the solved ground**: the 128 m and 16 m solves erode each point as the rock of the bed at its own height (B202: `erodibility_at`, `(T_shale/T)²` jumping up to 4.5× from bed to bed on the basement — slate 0.14, marble 0.18, granite 0.09, quartzite 0.04 of shale's), hold a hard bed at Perne's slope on flat stacks (B206: `hold`) and read the rock family's envelope by bed (B211: `family_at`, `cycle_hold`) — so every 138 m contour is an erodibility and strength step [C] | `VD_ROCK_BEDS=0` keeps the ledges (`treeline_4731088_1km_beds-off`) |
| From orbit, squiggly light/dark contour patterns inside some blocks | S1 again: the same 138 m beds drawn on the 128 m relief, seen from 6 000 km | `VD_ROCK_BEDS=0` removes them (`pinned_orbit_beds-off`) |
| From orbit, a grey-green square around the point under the eye with straight vertical edges (x ≈ 690 and 1 230 px), pink outside | **D2, no node data outside the client's row-tile square**: the far ground's colours are the node laws on the 8 km rows (`vd_client::substance::material_map_at`); the client holds the rows only in a square of row tiles around the eye (B28's tile square); outside it every texel falls back to today's paint (`substance::TODAY`, the moderate soil and the weathered rock face) — so the plants, the provinces and the beds all stop at the square's edge [C, measured] | the land colour outside the square does not move with `VD_PLANTS=0`, `VD_ROCK_BEDS=0` or the structure switch (RGB ±0.5 between all four renders at 1 500,250 and 600,800); inside it the plants move it 74 → 94 (red). The edge stays after 240 s (`pinned_orbit_today-late`): not a timing |
| From orbit, darker textured parallelograms (lower left, lower centre) with straight edges | **D3, the 128 m tiles held against not held**: a far piece is drawn on the 8 km rows ("rough") where any 128 m tile its stencils read is missing, on the 128 m ground where all are held (`chunks.rs` `is_rough`, `ParentMesh::rough`, `upgradable`); the advance calculation (B217) holds 8 410 finished and 4 309 far-copy tiles of the 47 682 land and shallow tiles (26.6 %) in this store — the pieces' square footprints draw the line [C, measured with `far_divisions`] | the `tiles` picture of `crates/bins/examples/far_divisions.rs` (finished tiles yellow, far copies lilac) laid over the render |
| (Not yet visible, behind D2) the provinces' straight edges | **D4, the plates' great-circle boundaries**: one province per plate cell (`land.rs`); the folded belt a straight band of one width along a bisector (`far_divisions` `province` picture). Once D2 is cured the provinces' colours reach orbit and these edges show | the `province` picture |

The ecotone switches (`VD_BENCH_ECOTONE*`) are untouched and off by default.

---

## 2. The cures

### 2.1 S1 + S2 — the structure interim: no bed at a fixed radius (BUILT, bench switch `VD_BENCH_STRUCTURE=1`; since B247 the drawing half is the game's default and the ground half's switch is `VD_BENCH_STRUCTURE_GROUND=1`, §5)

**The law.** The world move's outcrop rule (`docs/investigation/2026-11-11/world_move_outcrop_design.md` §4, ruled B232) puts
basement under the cover's base with NO units, and the units of every layered package at the published thickness forms —
exponential (Poisson unit tops) on platforms, mean 0.48 m (Wilkinson et al. 1999, *J. Sed. Res.* 69, 338–350 [S in
`docs/investigation/2026-11-06/bed_thickness_sources.md`]), two-lognormal in deep water — so the units lie UNDER the 16 m
cell; the formation-scale contacts (escarpments, the stripes seen from afar) are the column's packages, which only the
world move's 8 km solve computes (B236). Until the column exists the lawful reading at each place is therefore:

- **A basement province is its one massive rock**, no bed (B226 (2): "none on unlayered basement"): the crystalline shield
  granite (B232 Q7), the rift and the new floor basalt (the design's §4.1 step 4) —
  `vd_terrain::strata::Province::massive_rock`.
- **A layered province** (the folded belt, the shelf, the deep sediment) erodes as its stack: the harmonic mean of its
  rocks' `(T_shale/T)²` — the macro solve's own rule since B203 (Forte et al. 2016; Perne et al. 2017 [M: cited in
  `strata.rs`, not re-read]) — with the interbedded stack's own landscape envelope, the Chuckanut Formation's (folded
  interbedded sandstone and mudstone; Schmidt & Montgomery 1995, *Science* 270 [S in
  `docs/investigation/2026-11-07/rock_mass_strength_sources.md` §7.5]); no hard bed's hold (Perne's law needs a
  formation-scale cap: the column's).
- **The drawing** reads the same: the basement's composition its one rock, a layered province its stack's two strongest
  kinds in their split over its mean law colour; no per-pixel bed.

No height enters any of these, so nothing a point reads changes along a contour: no band, no ledge. No cap, no knob, no
noise. The 138 m spacing (a drawn number, a T9 defect the design already retires) is not read.

**Where.** `crates/terrain/src/strata.rs` (`Province::massive_rock`), `crates/terrain/src/fine/refine.rs` (`BedLaw::structure`,
`stack_erodibility`, `STACK_FAMILY`, `set_structure_bench`; test `the_structure_interim_reads_no_bed_at_any_height`),
`crates/bins/src/asset_forms.rs` (the shard's switch and the tiles' salted input words, as B214's try), `crates/bins/src/
fine_source.rs` (the switch read before the first solve), `crates/client/src/substance.rs` (`structure_on`,
`drawn_province_rocks`, the bed provinces not packed). Off (the default) every byte is today's.

**Client-only or generator.** Both. The drawing half is client-only. The solve half changes the 128 m and 16 m tiles (a
generator change in `vd-terrain`, read only by the shard's fine solves — the client reads finished tiles, B85; no data
crosses that does not already). In the game it is a FINE_VERSION and L2_VERSION bump.

**Prices.** Frame: none measured (one branch fewer in the shader's rock words). Data: none new. Tiles: every stored 128 m
and 16 m tile solved again — the advance calculation's 26–53 h a world version on this Mac (B217), the 16 m tiles on
demand; the bench's tile times in §3.

### 2.2 D2 — the far fold where the client holds no rows (PREVIEW BUILT on the bench; the shard's build is approved data, the owner's word to start)

★ BUILT 2026-11-12 (ruling B247 item 3): `far_shares_build.md` — the shard's fold, shipped after the coast mask, every far
texel drawn from it; the bench file switch `VD_BENCH_FAR_FOLD` below RETIRED.

B227 says a coarser rung shows the fold of the finer. Today the far ground past the client's row-tile square shows NO
fold at all — today's paint — and inside it a 4-node point sample per texel (`texel_nodes`: at rung 17 a texel spans about
62 × 62 nodes and reads 4 of them). The cure is the FAR SHARES pyramid ruled in B178 Q5 (SL6 yes): the shard folds every
node's ground (rock, cover and plant shares, exposure) once per world version into levels of 2ᵏ × 2ᵏ nodes, shipped by
level as the height pyramid is; the client's far texels read the level their footprint spans (inside and outside the row
square alike), so every rung is the area mean of the finer. MEASURED on the bench (`crates/bins/examples/far_fold.rs`): every
node of the home planet drawn by the client's own node draw with its plants and folded into levels 2–9 (4 × 4 to 512 × 512
nodes a cell) in 7–9 s on 6 threads; 32 B a cell (land share, exposure, five rock shares, seventeen cover shares, seven
plant forms, the heaviest province), 23.7 MB for all eight levels, 17.7 MB of it level 2; an orbit view (rungs 15–18) reads levels 4–7
(1.1, 0.28, 0.07 and 0.02 MB for the whole planet). The BENCH PREVIEW reads that file in the client (`crates/client/src/far_fold.rs`,
`VD_BENCH_FAR_FOLD=<file>`, off by default): every far texel spanning three nodes or more reads the fold at its level,
bilinear over four cells, and a nearer texel whose four nodes' rows the client does not hold reads the finest level (4 × 4
nodes), so no texel falls back to today's paint — a preview of what the shard's pyramid would ship; never the product's path (the client cannot
hold that file). It also cures most of "one colour a region": the texel is the area mean, not four nodes.

### 2.3 D3 — the far pieces on the rows against the 128 m ground (the advance calculation's completion)

No law is missing: a far piece is drawn on the rows until its 128 m tiles are solved, and the store holds 26.6 % of them.
The cure is the advance calculation finishing (B217, 26–53 h a world version) and the solve's own speed (B217: "its own
later step"). Any generator change to the fine solves (2.1) starts that clock again.

### 2.4 D4 — the plates' straight edges (B238, generator 30)

Ruled B238 (G1–G4: drifts as Euler rotations, the nearest real Voronoi edge, the kind read continuously, ridge–transform
staircases at Sandwell's spacing), bench only so far; it moves the world (generator 30). Once 2.2 carries the provinces'
colours to orbit, the folded belt's straight band and the plates' straight coasts show until B238 lands.

---

## 3. Readings (the renders' folder; pairs back to back, the clouds and waves held)

- **The drawing alone** (`VD_BENCH_STRUCTURE=1` on the client, today's stored ground): the colour bands and the 120 m stand's
  bed contact are gone at 120 m, 1 km and 10 km; the basement draws one granite. THE LEDGES STAY (they are the ground's).
- **The ground** (slot 9 on copy-on-write clones of the stores, the bench shard under the switch, its tiles under salted words,
  a fresh client cache): 755 raw tiles of both levels solved for the treeline stand and the keep-alive's, mean 26.8 s a tile
  on contended cores (two logins and a client build beside; today's 16 m tile is 18–51 s, B212/B229). At the treeline the
  ledges are gone with the stripes: the slopes are one rock's — long planar faces at the threshold with the channels cut in
  them. The ground under the stand stands 117–118 m lower than today's (the eyes, placed on today's ground, stand at 237 m
  and 1 117 m). At m1030 (a second run, the area solved again) the snow-on-treads / rock-on-risers stripes go with the
  ledges: one snow-covered face with its gullies; the ground there stands ~123 m HIGHER than today's (its 120 m eye fell
  3 m under the new ground: that picture is not delivered). Faint, evenly spaced horizontal lines cross the new planar faces
  at both stands; they stay with the clouds off, do not follow the beds' contours (checked by drawing the beds on the new
  ground) and cast thin shadows at a low sun. CAUSE OPEN, two candidates: the rung handovers' rings at constant distance from
  the eye (a drawing seam, B233), or the rock envelope's twelve tangent lines (`refine::ENVELOPE_LINES`, B209) leaving a
  slope kink at fixed heights over each hillslope's foot; the test is a second pose a few hundred metres higher (rings move,
  kinks stay). The far ring in these pictures stands on the
  rows (the bench's world has no advance calculation: D3).
- **More mountain stands, the drawing half** (m1036 and m1032 at 1 km, m1036 at 120 m): the white-and-dark bands and the
  sharp horizontal contact go; the ground's ledges stay. At m1030 (1 km, a low sun) the drawing half changes almost nothing:
  there the stripes are snow lying on the ledges' treads and rock on their risers — the ground's terraces themselves (S2).
- **The far fold** (`VD_BENCH_FAR_FOLD`, slot 8, today's ground): the square around the nadir and the pink block are gone;
  the plants and the soils read continuous across the old row square from orbit and at 1 000 / 300 km; with the structure
  switch the beds' contour squiggles go too. What still draws straight from orbit: the folded belt's band along a plate's
  great circle and the snowfields' edge beside it (D4, the plates), long straight coastlines at 300 and 50 km over m1030 (the
  same plates' boundaries, found in B235), and the faint relief of the 128 m tiles held (D3). Pairs at 1 000 and 300 km differ
  also where far pieces moved from the rows to the 128 m ground between the two shots (D3: the coast's outline changes with
  them — a W16 matter of its own).
- **Other defects seen on the way** (not this step's): horizontal bands inside the clouds seen from 120 m at m1036 (B226 item
  5); the beds' contour colours at m1030's 1 km follow the snow's blotches (B218's blend).

---

## 4. What the owner decides

1. **The stripes' cure in the game.** (a) Both halves now: the drawing and the fine solves (FINE_VERSION and L2_VERSION
   bumped; every 128 m and 16 m tile solved again — the advance calculation's 26–53 h a world version, B217); (b) the drawing
   half only now (client-only, no tile moves; the ledges stay in the ground until (a) or the world move); (c) neither until the
   world move's column (S0–S6). The ground's half makes the mountains one rock's long planar threshold faces with their
   channels — no ledge, but plainer than today's terraced look; the formation-scale relief (escarpments, rock bands, folds)
   is the column's, with the world move. RECOMMENDED: (b) now, (a) on the owner's look at the ground pictures.
2. **The far fold (B178 Q5, already approved data).** Build the shard's pyramid and its shipping by level (levels 4 and up
   about 1.5 MB, the orbit's levels 4–7 the same; the whole 23.7 MB only where a view reads levels 2–3), the client reading
   it as the preview does. ESTIMATE [A] 2–4 days (the shard's fold ~10 s a world version; the parts on an existing bulk arm if
   one fits, else the owner's word on a wire arm (SL6); the gateway's cache; the client). RECOMMENDED: yes — it removes the square and gives the far view its plants and soils.
3. **The plates' straight edges (D4)**: B238's laws in generator 30 with the world move (bench only today).
4. **The far pieces on the rows (D3)**: the advance calculation's completion (and the solve's speed, its own step).
5. **Owed with any adoption (HR5):** the bench code in the Tier-A crates is tested only in part — `the_structure_interim_reads_
   no_bed_at_any_height` (vd-terrain) and `a_fold_cell_is_the_mean_of_its_land_nodes` (vd-client); the fold's make, read and
   texel paths and the client's switches have no test yet. No suite, gate or coverage run was made (B74).

---

## 5. Ruling B247 items 1 and 2 (2026-11-12, afternoon)

### 5.1 Item 1 — the drawing paints no bed at a fixed radius (THE GAME'S DEFAULT)

**What changed.** The ground's drawing no longer reads the 138 m beds:
- `vd_terrain::substance::bare_rock` (new, the ONE generator): a province's bare rock as the ground shows it — a basement
  province its one massive rock whole (`strata::Province::massive_rock`: the shield's granite, the rift's and the new floor's
  basalt), a layered province (the folded belt, the shelf, the deep sediment) its stack, its four rocks a quarter each. No
  height enters it. The node law (`substance::node`, both hosts) reads it for its bare and threshold nodes; `province_rocks`
  stays the four rocks' expectation (the bed draw's, which the fine solves and the cell pass still read).
- `vd_client::substance`: `node_draw_wet` reads `bare_rock`; `pack` never sets the bed word's top bit (the shader's per-pixel
  beds unreached); `TexelWords::bed_provinces` removed; the switches `VD_BENCH_STRUCTURE` (the drawing's) and `VD_ROCK_BEDS`
  retired. The `BedTable`, the band table's bed block and the shaders' `bed_slot`/`bed_rock` stand DORMANT (unchanged cost),
  to be removed or reused for the column's packages at the world move (DEFERRED D-TERRAIN-18).
- The ground half stays a bench: `VD_BENCH_STRUCTURE_GROUND=1` on the shard (`vd_bins::asset_forms`), its tiles under the
  same salted words as B246's.

**SL10.** The drawing's rock is now the shared node law's (one function, both hosts; the far shares the shard folds read the
same node draws), so no client-only copy of a law exists. The CELL PASS (`vd_recipe::cell::CellCharter::bed_rock` through
`chunk::charter_of`) still gives a column's veneer band (7–46 m deep) the four rocks by 138 m bed — the same bytes on both
hosts (no drift), but not what the surface shows. Not changed here: every cell's substance is in the golden chunk table
(`crates/terrain/tests/golden_home.txt`, `terrain_pin`), and a recipe change asks a `GENERATOR_VERSION` bump, which moves the
world tag and makes every store refuse to open (every realm solved again). The veneer band is slice 8d's (its topsoil is the
biome's sand/dirt/snow/gravel, never the drawn soil), and the volume step (B99 step 4) replaces it. The owner's word is owed
on moving it sooner.

**Pins.** None moves: no recipe, cell pass, fine solve or artifact byte changed (the fine solves read `BedLaw`, untouched with
the ground switch off). Not run (B74). Tests by name: `vd-terrain` `substance::tests` (20, with the new
`the_bare_rock_is_a_basements_one_rock_and_a_layered_provinces_stack`), `fine::refine::tests` (13); `vd-client`
`substance::tests` (11, with the drawing rule's own `the_drawing_paints_no_bed_at_a_fixed_radius`), `far_fold`, `ecotone`.

### 5.2 Item 2 — the ground half at fixed camera poses

**The rig.** Slot 9 on copy-on-write clones of slot 8's stores (`cp -c`, the cluster down; the live store never opened), one
binary set for every variant (`today` the shard with no switch, `ground` with `VD_BENCH_STRUCTURE_GROUND=1`), the client with
item 1's drawing on both sides. The eye is an ABSOLUTE pose in the planet's frame (`VD_SPAWN_POSES`; the capture's suit holds
it still, G-HOVER), never a height over the drawn ground: the treeline stand 4731088 at 120 m, 1 km and 10 km over TODAY's
ground (the ground half's stands 117 m lower there, so these eyes stand 237 m, 1 117 m and 10 117 m over it); m1030 at 1 km
(880 m over the ground half's, 123 m higher) and at a new 120 m pose over the HIGHER ground (243 m over today's); m1032 and
m1036 at 1 km. THE SAME SUN: the universe tick starts at each cluster's boot, so every stand is shot at the same offset after
its boot on both sides (the capture's `--shoot-at`); the star's elevations of a pair agree within 0.01° (§5.4).

**Found on the way (the machine, not the law):** every boot re-runs the two far planets' first solves together
(`17782101822166660494`, `17313999383825979787`; their stored worlds are another build's), 16 + 7 GB on this 24 GB Mac, the
swap ate 5 GB of disk and neither landed in 30 minutes; the bench stopped those two realm processes whenever they passed 1–2.5 GB
(a watcher in the bench's scratch), the same on every variant — they draw no pixel at these stands. Even so a run's swap took
3–4 GB of disk (the home shard 5–10 GB, the capture client 7–9 GB on this 24 GB Mac): the captures ran with 5.5–9 GB free, under
the session's 8 GB floor, behind a guard that stopped a capture client at 5.5 GB (it took one frame, m1036's retired view). A
home realm with no occupant shuts down between two logins and comes back slower than the gateway's bootstrap time, so every
boot needs a keep-alive login.

### 5.3 The faint lines: THE CAP-ROCK BENCH, still drawn over the fine ground

**Seen.** On the ground half's planar faces, thin horizontal lines, evenly spaced, casting thin shadows at a low sun, with the
clouds off as on.

**Tests, in order.**
1. *Do they follow the beds?* B246's report said no. Drawn over the SAME ground at the SAME pose with today's beds coloured
   (`treeline4731088_1km_new-ground-with-todays-beds-drawn`), every faint line lies ON a bed contact — and where the contact
   jogs over a spur, the line jogs with it. They follow the beds.
2. *Are they in the solved ground?* The stored 16 m tiles of the stand's 3 × 3 block, read back from the clone with the cluster
   down (`examples/face_lines.rs`, a hillshade at a 12° sun; `support/treeline4731088_16m-tiles-hillshade_PAIR_today-vs-ground-fix.png`): today's tiles carry a ledge along every contour; the ground half's
   tiles carry NONE (dendritic gullies on smooth faces). So the lines are made after the tiles.
3. *Rings or fixed?* The same place 300 m higher (`treeline_raised300m`): the lines stay on the same ground features (they
   cross the right-hand face beside the same gully), so they are fixed on the ground — not the rung handovers' rings around
   the eye.
4. *The cause, by switch.* The column rule — both hosts, `vd_recipe::plan::column_height_at` and `column_height_of_axes`, the
   path the fine ground's own height takes — still applies THE CAP-ROCK BENCH (`vd_recipe::terrace`, slice 8a stage 4): it pulls
   the drawn surface toward the nearest HARD bed's top, a fixed radius every 138 m, at rungs 0–4 (its fade by the tread's
   cells). On today's ground it hides in the solve's own ledges; on the ground half's planar faces it is the only step left. With
   it retired on the client (`VD_BENCH_CAP_ROCK_OFF=1`, `vd_terrain::body::set_cap_rock_retired_bench`: the terrace's
   strength nought at every rung), the same pose and sun draw the faces with no line
   (`support/treeline4731088_1km_lines-cure_PAIR_ground-fix-vs-cap-rock-retired_clouds-off.png`; at a 10° sun
   `support/m1030_1km_low-sun-10deg_upper-half_TOP-ground-fix_BOTTOM-cap-rock-retired.png`).

**The cure is the owner's own ruling, not a new law.** B202: "the cap-rock bench RETIRES EVERYWHERE" — ruled with generator
29's world change for the carve, which B206 then retired, so the bench's retirement was never built (DEFERRED D-TERRAIN-14
lists it as standing). The bench is not a law (a seed's hardness draw times a strength solved from the ladder's tolerance);
retiring it adds no cap, clamp or knob. The 12 tangent lines of the rock envelope (B209) were the other candidate: they would
break a face's slope by 3–11° at 107/219/446/913 m over a hillslope's foot for the sedimentary family, but no such break shows
in the tiles; nothing was changed there.

**What retiring it costs in the game (MEASURED, `examples/cap_rock_cost.rs`, both ways in one process against the committed
tables; the control reproduces every committed line).** Its strength today is 0.56 at rungs 0–3 and 0.30 at rung 4, nought from
rung 5.
- No frame cost (one multiply by nought), no data crossing, no tile solved again: no stored byte reads the terrace (the
  artifacts, the 128 m and 16 m tiles, the climate records); chunk cells are not stored (no block store yet).
- THE GOLDEN CHUNK TABLES MOVE: the cell table (`crates/terrain/tests/golden_home.txt`, `terrain_pin`) 268 of 4 374 lines,
  the mesh table (`golden_home_mesh.txt`, `mesh_pin`) 238 of 1 458 surface rows (its composed and seating rows not computed),
  all at rungs 0–4. `golden_home_z.txt` (the solve's rows) does not move.
- THE WORLD IDENTITY HOLDS: the measured half on the golden fields stays `HOME_IDENTITY_MEASURED` (0x37cf3d0a57f5fe0c) — the
  eight self-check chunks do not meet a hard bed's tread — so `home_body_pin`, `home_artifact_pin` and the login check do not
  move; the recipe-alone self-check (no pinned value) does.
- `GENERATOR_VERSION`: the pins' own rule asks a bump for a deliberate recipe change once a world is saved, and B202 ruled this
  very retirement with "28 → 29, the goldens, the pins and the self-check re-recorded". A bump moves the store label
  (`vd_bins::world_generation`): every store refuses to open, so EVERY REALM SOLVES AGAIN (the home planet's first solve, the
  far planets', the fine tiles on demand and the advance calculation's 26–53 h). Without a bump nothing is solved again; the
  price is that two builds drawing different near ground would still pass the login check (the identity holds) — a dev-only
  risk while one tree builds both hosts. THE OWNER'S CHOICE: (a) now, the two tables re-recorded, no bump; (b) now with a
  bump (every realm solved again); (c) with generator 30's world move, which solves every realm again anyway.

### 5.4 The renders and the honest look

Folder `~/Downloads/voxeldust_ground_fix_2026-11-12/` (outside the repo): `<stand>_<height>_<variant>.png`, the variants `today`
(today's ground, item 1's drawing), `ground-fix` (the ground half) and `ground-fix-cap-rock-retired` (the ground half with the
cap-rock bench retired on the client), and one `TRIPLE` sheet a stand (`PAIR` at m1036: its third frame was lost to the disk
guard); `support/` holds the line tests (the beds overlay, the 16 m hillshades, the 300 m higher pose, the clouds-off and
low-sun crops). Every frame is the game's drawing (the reconstruction at 0.67, the one geometry pass, `built29`, the clouds held).

**The same sun.** Each stand's three frames at one offset after their cluster's boot; the star's elevation (today / ground
fix / retired): treeline 120 m 54.646° / 54.639° / 54.725°, 1 km 54.820° / 54.818° / 54.915°, 10 km 54.984° / 54.988° /
55.064°; m1030 1 km 9.754° / 9.748° / 9.861°, 120 m 9.986° / 9.980° / 10.094°; m1032 55.440° / 55.436° / 55.517°; m1036
72.043° / 72.038° / —. (The retired frame is 150 s after its pair, about 0.1° of sun.)

**Where the ground moved under the eyes** (the eye's height over each drawn ground): the treeline 117 m LOWER (120 → 237 m,
999 → 1 117 m, 9 999 → 10 117 m); m1030 123 m HIGHER (1 003 → 880 m; the new 120 m pose 244 → 120 m); m1032 223 m HIGHER
(1 001 → 777 m); m1036 72 m HIGHER (1 001 → 929 m). So the same pose frames different ground: at the treeline's 120 m today's eye
sits under a nearby hillside, the ground fix's looks over the whole valley; at m1032 today's eye sees crags and peaks, the
ground fix's a smooth slope 223 m nearer.

**The far ring is not equal:** today's bench world holds the advance calculation's 128 m tiles, the ground fix's only what its
views asked (11–456 far pieces still on the 8 km rows at the shots; `rough` in the summaries) — D3, far from these stands' faces.

**THE HONEST LOOK.** The ground half removes what it was meant to (the ledges and their snow-on-treads stripes), and with the
cap-rock bench retired its faces carry no line at all. But it is PLAINER than today at every mountain stand, not better: long
uniform faces standing at the threshold slope (one rock's, or the stack's), combs of short gullies, no crags, spurs or rock bands —
at the treeline 1 km the view becomes one huge planar wall where today's shows a dissected range to the sea; at m1030 one smooth
snow face where today's shows layered rock; at m1032 a bare slope where today's shows peaks. From 10 km and at m1036 the two are
close. Today's ground, with item 1's drawing (no colour bands), reads as more believable than the ground fix despite its ledges.
The formation-scale relief the ground fix lacks (escarpments, rock bands, folds) is the world move's column (B232, B236); the
ground half alone should not be adopted before it. The cap-rock bench's retirement is worth taking on its own (it is a non-law
the owner already ruled out), on today's ground as well.
