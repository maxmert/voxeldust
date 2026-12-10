# The run-on fold in the far copies (ruling B377)

2026-12-09. The owner: *"Server folds the run-on"*: the planet's shard folds the 128 m level's run-on into the 128 m tiles' far copies
(SL6 yes: a new plane in the far copies), so a far texel reads the same canopy law as the near ones.

## 1. The defect, measured

The descent from 400 km (`client-v22-b380e`, `VD_DEBUG_PLANTS_NONE`'s `CANOPY_SRC` lines) showed stair-stepped beige blocks from 7 km
down to ~1 km. With the canopy term off they vanish, and a piece's words never change on a rebuild. The canopy cover depends on the data
the piece read when it was built. Over the stand's 6.6 km square:

| Rungs | What a canopy sample read | Crowns' cover |
|---|---|---|
| 6 | the 16 m canopy plane (25 %) and the 128 m level's run-on (75 %) | 0.51 / 0.63 |
| 7–8 | the 128 m level's run-on | 0.55–0.63 |
| 9–13 | the 128 m **far copies' heights alone** (no run-on, no topsoil) | 0.30–0.38 |

Every first build of the descent: the 16 m plane 0.456, the run-on 0.588, the far copies 0.317, the nodes' rows 0.212. In a descent the
coarse pieces stand in until the finer ones land: half the forest, in blocks. Past the 128 m tiles' ask edge it is permanent: the far
rungs draw half the forest the near ones draw over the same ground. Within 18 km the far trees' rasters hide it once they come. This is
B227's defect (every rung the same view, only coarser).

**Why the far copies read less.** The canopy law takes a place's water as `rain + runoff·(A − 1)`, with `A` its upslope area in 16 m
cells (`vd_client::ecotone::point_water`). The forest stands where the valleys gather water. A far copy holds only the mean height of
its 512 m–4 km cell, so the law reads `A = 1` everywhere: every place a ridge. The law is nonlinear in `A` (it saturates in the
valleys), so the mean area would not do either. The far texel must read the law over the DISTRIBUTION of the areas in its cells.

## 2. What crosses

Each far-copy cell (levels 2–5 of a 128 m tile: cells of 4² to 32² level-0 cells, 512 m to 4 km on the home planet) carries **the
count of its level-0 cells in each run-on class**:

- a class by the upslope area `A` in the level's own cells (the multiple-flow area of `runon_cells`, the cell itself included):
  class `b = min(7, ⌊log₂ A⌋)`, so eight classes `1, 2–3, 4–7, …, 64–127, ≥ 128` (≥ 2 km² on the home planet);
- the counts are integers and sum exactly: a level-`k + 1` cell's counts are the sums of its four level-`k` cells'; a cell's counts sum
  to `4^k` (its land and water cells alike — the far copy's existing wet plane gives the dry share);
- no capacity plane: MEASURED (§6.1) the topsoil's capacity changes no sample's crowns.

The client reads a far texel's sample as the law at each class's representative area `2^(b + ½)` (in 16 m cells: × the level ratio,
64 on the home planet, as the near reading's `per`), weighted by the class's count, with the far copy's dry share. Where the fold is not
held (an old record, a tile not yet re-solved), today's reading stands.

## 3. Where it is computed: one function on the shard

- `runon_cells` moves from `vd-client` into `vd-terrain` (`fine::runon`), ONE implementation for both hosts (SL10's spirit: the client's
  near run-on plane calls it too). Its index arithmetic is rewritten over rows and columns (the crate's integer-division lints); its
  float arithmetic is the plain IEEE sort-and-share it is today (B64: the same answer on any host and core count).
- `fine::tile::runon_fold_levels(heights0, side, halo)` folds the finished square's areas into levels 2–5's class counts.
- The planet's shard calls it in the worker's `Job::Finish` beside `finish_water`, where the nine raw fields are at hand: the halo is the
  raw block's margin (64 cells = the client's `RUNON_HALO` on the home planet), so a tile's edge cells see their neighbours' slopes.

## 4. The records

- New forms for the finished record with its rivers and the fold, and for the range record with the fold; the fold's eight planes coded
  per level by the tiles' adaptive Rice coder after the three water planes. `range_label`, `water_range_record`, `water_range_cut`,
  the decoders and the client's duplicate check take the new forms; the gateway caches them as today.
- The client's book keeps the fold per held level (`HeldLevels`), never dropping it when finer levels arrive without it.
- **No new fine version.** The fold changes no height: the 128 m tiles' input word, the 16 m tiles and every disk cache stay. The
  advance's done test reads a stored record's FORM: a tile whose far copy or finished record has no fold is solved again (its heights
  byte for byte, the pins' gate unchanged). The client's disk cache re-asks an old-form record.
- The wire: `PROTO_MINOR` 47 and the floor 47 (an older client cannot read the new forms), as minor 46 did for the river list.

## 5. Costs

- **The re-solve:** every land and shallow 128 m tile (53 674) through the advance again, ~9.5 h on all cores with the cluster up and
  nobody looking (B269).
- **Size:** about 8 × 21 760 counts a tile beside today's ~40 KB far copy; measured on the bench before the move (SL6's honest size).
- **The client:** up to eight law evaluations a far sample in place of one (most cells hold three to five classes); measured as the
  coarse pieces' build time.
- **Tests:** the new `vd-terrain` code at HR5's 100 % (Tier-A): the fold's sums, the levels' exact sums, the records' round trips and
  range cuts; the client's parse and merge.

## 6. Measurements before the build

1. **The plane set** — MEASURED (`client-v22-b380f` at the 6.3 km eye, pose 1977; 8.3 million samples with the 128 m run-on): the
   law's crowns with the run-on and the capacity 0.667–0.704 at rungs 6–13, without the capacity THE SAME to the third decimal, with
   neither 0.432–0.591. The run-on alone carries the gap; the capacity does not cross.
2. **The fold's accuracy** — MEASURED (`client-v22-b380g`, pose 1977, 8.1 million samples where the run-on is held): the law over a
   level-2 cell's eight classes (each at `2^(b+½)·64` 16 m cells, the far copy's level-2 height and wet share, no capacity) against the
   run-on law at the same places — 0.423/0.422, 0.538/0.536, 0.600/0.599, 0.662/0.661 … at rungs 6–16, the ratio 0.999–1.003; per
   piece the difference's median 0.000, p10 0.000, p90 0.005 (1 887 pieces). The fold reproduces the near law.
3. **The size** — the coded fold a tile, and the store's growth over the planet.

## 7. Judged by

The descent from 400 km rendered before and after at the same poses (the 6.3 km and 4 km frames, the film); the far rungs' crowns over
the stand's square within a few hundredths of the near rungs'.
