# The loading's bare look and its steps (2026-12-12; rulings B383, B384)

The owner on the B382 films (desc16on/off, the desc15 descent from an EMPTY tile cache — a first visit): *"During descent in both cases
we didn't have any assets or details loaded till first vegetation blended … there are areas visually different and not blended into
each other which look like steps."* B383 (*"make all generic, so the cure works on every planet"*), B384 (*"Agree with the order"*).

## 1. Diagnosed (desc17dbg: the same descent, every piece tinted by its state, `VD_DEBUG_PIECE_STATE=1`)

- The flat, bare areas from ~6 km to ~1 km are FINISHED pieces (their maps on the whole ground: untinted). They draw the vegetation's
  STAND-IN (B372: where a place's plant tile is not built, the canopy term whole, the cover's smooth mean — no crowns' pattern, no
  trees). A built tile draws its crowns' own pattern and the real trees; the two meet at the tile's square edge — the steps.
- Of the 12 759 pieces the descent built: 956 on the rough ground, 1 660 reading a coarser ground somewhere, none with its own ground on
  the 128 m level, 1 941 without a map — none of those in the frames.
- THE PLANT TILES ARE LATE: their placing starts only under `try_trees::EYE_OVER_RADIUS_M` (30 km over the body's radius — 17 km over
  the ground there, 90 s before the touchdown); a tile takes 0.83 s (median; p90 3.4 s; 60 % the canopy law's shares) on half the cores;
  882 tiles over 4.6 min, 148 / 295 / 89 … each 30 s — the near ring (~300 tiles within 2.5 km) fills only at the touchdown.
- High up (29 km, 12 km) a bare patch inside forest steps like a grid: the far levels' cover — cause still to read (the canopy term's
  own debug view at that height), not B363's outcrop line (that is drawn only on the 16 m grid).

## 2. The order (B384)

1. The stand-in matches the finished look at every distance — first MEASURED: the 2 km stop captured finished and with the stand-in
   alone (`VD_TREES=off`), block by block (`scratchpad/front_renders/tone_chain.sh`, `tone_ratio.py`).
2. The far forest's edge from the ground's own fields, smoothly (B233).
3. The plant tiles built ahead (their placing started by the time the eye needs them at its speed, not at a fixed height) and cheaper;
   the gateway's tile lead (`FineLead::STATED`, a fixed 4 s) by the measured delivery time.
4. Judged by a first-visit and a return film.

## 3. Item 1 measured: the stand-in's tone already matches — where its far tile is held (2026-12-12)

The descent's 2 km stop (`tone_chain.sh`, `tone2_chain.sh`), settled, the exposure, wind and clouds held; the lower 60 % of the view
in 1 180 blocks of 32 px (`tone_ratio.py`):

| stand-in | luminance stand-in / finished (p10 / p50 / p90, mean) | channels (whole view) |
|---|---|---|
| `VD_TREES=off` (no trees and NO term: not the stand-in — the bare floor) | 1.06 / 1.20 / 1.48, 1.24 | R 1.26, G 1.20, B 1.19 |
| `VD_TREE_TERM_ONLY=1 VD_SHRUB_TERM_ONLY=1` (the term whole — B372's stand-in) | 0.95 / 1.00 / 1.08, 1.01 | R 1.05, G 1.00, B 1.01 |

The stand-in matches the finished view within a few per cent: its pattern is the far ring's very trees' cover (B301 item 4, the 8 m
clumps), only the single tree dots missing. So the descent's flat look is the stand-in WITHOUT its far tile — the law's smooth share —
and the far tiles were the last built: in desc17dbg the first far tile came at 10:51:10, the eye 79 m over the ground, 255 s into the
descent (882 near tiles from 10:50:04; 379 far tiles 10:51:10–10:54:41). Item 1 needs no tone change at 2 km; the cure is item 3's
order — `try_trees::tiled_trees` now asks the tiles by how large they stand in the picture (the eye's distance in three dimensions over
the tile's side): far tiles first while the eye is high, the near tiles under it once it is low.

## 4. Ordering the plant tiles by their size in the picture: tried, worse, reverted (2026-12-12)

desc18 (the same first-visit descent, the far tiles asked by the eye's 3D distance over the tile's side): the far tiles started with
the near ones (38 far, 34 near in the first 37 s) but the trees' threads (half the cores) made ~30 far and ~60 near tiles each 30 s
while the view from 6 km spans ~100 far tiles; a near tile took 2.7 s (median) against 0.83 s. At 850 m the old order had trees over
most of the view, the new one two kilometre squares of pattern in flat ground (`stripes/b382/order_compare.jpg`). Reverted. The
client's placing cannot cover a fast descent's view: the cure must make the pattern cheaper or bring it with the ground.
