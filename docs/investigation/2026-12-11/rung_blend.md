# The rungs' blending in time (2026-12-11)

The owner (after B381): *"Please continue with the terrain plan, don't compromise quality, make sure that we have seamless
experience. Maybe we should include rungs blending, so the change even more seamless?"*

## 1. What blends today

- **By distance.** Rung L's fade-out band IS rung L+1's fade-in band (`vd_client::ladder_view::fade_bands`): the shape morphs
  to the coarser mesh across it and the detail normals go from the finer rung's to the rung's own (`ladder_fade.wesl`,
  `detail_shade`: `mix(own, fine, whole(d) · arrival)`).
- **In time, a late piece.** A piece that lands while a coarser stand-in is drawn in its place enters on the stand-in's
  drawn surface and rises over `ARRIVAL_RAMP_S` = 0.5 s (B18 Q7; `vd_client::arrival`), its normals ramped with it (they start
  at its own rung's, the stand-in's finer ones). The covered stand-in sinks under it over the same ramp, then is released.

## 2. What still switches in one frame

1. **An arriving piece's materials.** `material_words` (the rock and cover kinds and shares, the snow, the fine plants, the
   floor) is read from the piece's own slot at once; the stand-in drew the same place from its slot, one rung coarser (8 of
   its 16 material texels over the piece's footprint, from its own level's data). No weight ramps them.
2. **A rebuilt piece.** A key already drawn enters whole (`arrival_stamp`: no ramp flag) — the shape and the materials of
   the new build replace the old in one frame (a piece built before its canopy plane or a finer tile arrived).
3. **Objects** (trees, shrubs, grass, rocks) appear with their tile's batches — to be read in the same recordings.

## 3. The measurement first (after the planet's re-solve: one planet solve at a time, no captures during it)

- `VD_RAMP_CLOCK_FPS=60` (new, `TerrainConfig::ramp_clock_fps`): the ramp's clock steps one 60 Hz frame per drawn frame, so
  a consecutive record (frames seconds apart while the files are written) shows each ramp over the frames a display draws it
  in. Every other clock keeps its seconds.
- At each stand (the walker's, a conifer stand, a mountain) a login with `VD_LOADING_SCREEN=0` and the eye still: a
  `vdctl record --consecutive` while the ground loads, then one when it is whole; `examples/still_eye` reads both by the eye's
  rule (B27). The seen changes of the loading record less the loaded one's (the reconstruction's own specks, B317) are the
  arrivals'. A descent held still at 2 km and 300 m the same way.
- The seen patches mapped by cause: a piece's arrival (its first ramp frames), a rebuild, an object batch.

## 4. The blend (built behind a switch once §3 shows the pops)

- **One rule for both cases: each piece's words fade in from the words drawn there before it.** A small table by detail
  slot — the previous words' slot, the place's mapping into it (the rung difference and the offset in its footprint), the
  clock it began — read by the fragment shader only while its weight is under one. An arriving piece's previous words are
  its stand-in's (the covering column, `vd_client::arrival::covering_column`); a rebuilt piece's are its predecessor's
  (the same footprint, no offset).
- **The previous slot is held for the ramp.** A `DetailLease` frees its slot on drop; the fading piece holds the previous
  lease (shared) until its ramp ends, so the atlas never rewrites a slot a ramp still reads.
- **What mixes.** `detail_shade` runs its words-dependent part a second time at the previous slot; the paint, the textured
  share, roughness, occlusion, the star's light share and the river share mix by the weight; the normal stays the piece's
  own (already ramped); the canopy's species code is the nearer side's. Twice the material work, only for the pixels of
  pieces inside their half second.
- **No blur, no lost detail:** every frame outside a ramp draws exactly today's picture; inside one the pixel moves from
  what was drawn to what is drawn now over half a second instead of one frame.
- Judged by the same recordings with the switch on and off, pairs for the owner's look, and the frame's cost at a fast
  descent.

## 5. Built behind the switch (2026-12-11, `VD_WORDS_RAMP=1`; off, every byte of the shader and the landing is today's)

- `vd_client::arrival::ramp_mapping` / `ramp_place`: the mapping word (k in four bits, the offset fourteen bits each) and the
  place rule the shader runs, unit-tested (a rebuild, two rungs up, outside the footprint, another face, past fourteen rungs).
- `detail.rs`: `DetailLease` is shared (`Arc<SlotHold>`, the slot freed with its last holder); `DetailAtlas::words_ramp` queues a
  slot's record into the lattice buffer past every slot's block (`ramp_offset`), uploaded with the lattice words; the shader's
  `words_ramp_record` finds it from the own array's pages; the agreement test pins both lines and `CHUNK_EDGE_CELLS`.
- `terrain.rs`: at a landing with a slot, `older_words` picks the old build's lease (a rebuild whose map differs) or the cover's
  (`cover_of`, a slice in the picture holding a slot) and its mapping; the record is written for every lease (nought where
  nothing was drawn); the older lease is held in `word_holds` for two ramps from the landing's clock.
- `ladder_fade.wesl`: `detail_shade` is now a wrapper over `detail_shade_words(in, dp, dq, WordsAt)` — the words (material
  words, grass, snow deposit, canopy word and kinds) read where `WordsAt` says, the normals' texels the piece's own unless the
  older words are its own footprint (a rebuild); under `WORDS_RAMP` a pixel of a piece inside its ramp is shaded from both in a
  two-pass loop (one copy of the code) and mixed by the ramp's age.
- `VD_RAMP_CLOCK_FPS=60` (`TerrainConfig::ramp_clock_fps`): the ramp's clock steps one 60 Hz frame per drawn frame, for
  consecutive records.
- The measurement (`scratchpad/front_renders/wr_chain.sh`, after the planet's re-solve): the walker's stand on foot (pose 1885,
  a fresh tile cache, a consecutive record from 8 s while it loads, then the loaded one) and the glacier valley's descent
  (pose 1991, the B380 pilot, consecutive while it loads at a still eye, then loaded), each off and on, by `still_eye`.

## 6. Measured (2026-12-12, the re-solved planet; `scratchpad/front_renders/wr_rerun2.sh`, `wr_chain3.sh`)

The descent from 400 km (pose 1991, the B380 pilot) held still at two stops, off and on back to back (`VD_RAMP_CLOCK_FPS=60`, the
trees' and grass's wind and the eye's adaptation held); three 300-frame consecutive records (0–10 s, 25–35 s after the stop, and
loaded), read by `still_eye` (rows 430–1075). Seen patches per step held / flicker, and the most visible level, off → on:

| Stop, record | held / step | flicker / step | most visible |
|---|---|---|---|
| 2 km, 0–10 s | 18.5 → 15.7 | 1.9 → 0.8 | 203 → 36 |
| 2 km, 25–35 s | 7.4 → 8.3 | 0.23 → 0.24 | 9.3 → 12.1 |
| 2 km, loaded | 4.7 → 3.8 | 0.22 → 0.26 | 8.4 → 9.4 |
| 63 m, 0–10 s | 163 → 157 | 9.8 → 10.1 | 80 → 47 |
| 63 m, 25–35 s | 97 → 99 | 4.5 → 5.7 | 47 → 51 |
| 63 m, loaded | 94 → 94 | 4.1 → 5.8 | 50 → 38 |

- **No strongest jump at either stop was a material switch.** At 63 m (a view ~50 m across) ~2 270 pieces land in the first 10 s,
  almost all outside the picture; its jumps are glints a few pixels wide in both runs.
- At 2 km the seen pops are (1) what looks like a piece on the rough ground (flat, pale, straight-edged) rebuilt on its final ground
  in one frame (level 134, off run, near the right edge; no such patch stood in view when the on run's record began: arrival timing
  differs run to run, so one run a side cannot compare it) and (2) trees along a ridge appearing with their batch (level 69 off,
  24 on). The words ramp fades a rebuild's paint, not its shape (a rebuild enters whole), and does not cover objects.
- The frame at the still stands: 28.7 → 28.8 ms (nothing ramps there); a fast descent's cost not yet measured.
- Proposed (the owner's word owed): the switch stays off; a rebuilt piece rises from its predecessor's drawn surface as an arrival
  rises from its stand-in; objects fade in over the same half second; judged by three runs a side at the 2 km stop, counting jumps
  over level 30, with the descent's frame cost. Report: https://claude.ai/artifact/W9NTAyjzkky5oCX5KineAe

## 7. The two cures, built behind switches (2026-12-12; B382, the owner: "Let's try")

**A rebuilt piece rises from its old build's surface** (`VD_REBUILD_RAMP=1`; off, a rebuild enters as before).
- The lane remembers the ground each resident piece's own field stood on (`ChunkGeometry::own_ground`: the rough view, the coarse
  view, or the whole ground) and hands it to the piece's next job (`ChunkJob::before`).
- A rebuild on a finer ground (`OldGround::finer`) makes the key's surface again on the old view, as a finer piece's morph reads a
  parent's (`ParentMesh::build_in`). It meets each surface vertex's radial with it in the vertex's own lattice cell, then the eight
  around: `chunks::old_offsets`, `ChunkGeometry::previous_m`. A skirt is never cast and takes the offset of the edge it hangs from.
  The culling box takes the start.
- The offset rides as an IEEE half float in the quarter word's two spare bytes (`arrival::previous_bytes`: 0.1 m at 300 m), so
  no vertex grows.
- The tag of a key the picture showed, built again, is the covered flag without the stand-in's (`arrival::REBUILT_FLAG`), a pair no
  other tag carries; `tag_covered` now reads the pair.
- All three vertex stages (`ladder_fade.wesl` with its motion, `ladder_fade_prepass.wesl` for the depth and the shadows,
  `probe.wesl` with its moving mark) place the own place `own + radial · previous · (1 − b)`, `b` the rebuild's age over the ramp,
  before the band's morph and sink. The snow line reads the drawn height.
- Its light and paint fade from the old build's through the words' ramp's record (the `WORDS_RAMP` define is on with either
  switch):
  - the old build's slot where it drew another map (same footprint, its own normals);
  - else, where it drew no map, its plain look (`detail::WORDS_PLAIN`, `plain_shade`): the vertex paint's law colours by the
    drawn facet's slope, lit by the drawn facet's normal, which at the landing is the old surface.
- A piece painted by its vertices fades its light from the drawn facet too.
- The fine build of a rough key keeps its ramp from the coarser surface only where the worker found no old surface.
- The landing log counts the rebuilt pieces and those that rose (`rebuilt`, `rebuilt_risen`).
- Tested:
  - the tag's pair and weights (`arrival` tests);
  - last frame's weight (`motion`);
  - the half float's bits;
  - the old-surface cast on the moon's fixture, where the rough view is the same ground: every surface vertex meets its own
    surface within a millimetre; the skirts take their edges'.

**The objects fade in** (`VD_OBJECT_FADE=1`; off, as before).
- Every tree, grass and rock tile records the ramp's clock (the ground's arrival clock, `Terrain::frame_ticks`, so a consecutive
  record sees it frame by frame) when it is first made, and a tile made again keeps it.
- Each frame its batches carry their age over the arrival ramp (`try_trees::tile_fade`, `TreeBatch::fade`) in the per-frame
  placement's spare word.
- `tree_pass.wesl`'s `faded_out` keeps a pixel only where the hash of its place in the tile's frame, a 4 cm cell fixed on the
  plant, stands under the fade. It runs in every pass: the depth, the shadows and the surface. With the switch on, the bark's and
  the rocks' depth and shadow pipelines take a fragment stage for it.
- The ground's canopy term gives way to the trees over the same ramp: the crown table's slot mark carries the fade's remainder over
  four, and `near_tile_fade` mixes the term's dropped share from whole to the trees' split. Its raster's readers take the mark's
  two low bits.
- The far trees on the GPU (one draw for every far tile) carry no fade yet.

**Judged** by `scratchpad/front_renders/wr_chain4.sh`: the 2 km stop, three runs a side alternating, both switches together, by the
eye's rule (the jumps over level 30), the pairs of the strongest jumps, and the descent's frame cost.
