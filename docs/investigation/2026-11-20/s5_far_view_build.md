# S5, the far view: the build plan (the world move's design §5.4; rulings B178 Q4/Q5, B227, B233, B247, B262)

S4a draws each near pixel's rock from the world's rock record by the pixel's own height. Every rung must show the same view,
only coarser (B227): a far texel's rock is the AREA FOLD of the rock the near texels draw over the same ground. Today the far
texels still draw each 8 km node's PROVINCE's rocks, so the view changes where the client's record tiles stop. This plan
states what changes, the data and its price, the slices and their checks.

**Marks.** [A] arithmetic or code reading; ESTIMATE not measured.

## 1. What exists

- **The far shares** (B178 Q5, built by B247 item 3; `vd_terrain::far_shares`): per 8 km node, folded by area into levels of
  `2ᵏ × 2ᵏ` nodes, one byte a plane: land, exposure, each cover kind, each life form, and **each province's share** (8 planes,
  5 used). The client (`vd_client::far_fold`) turns a province into its rocks through `province_rocks` — the old bed draw.
  2.17 MB coded for the home planet, levels 2–11; the planet's shard folds it once per world version (~2 s on six cores).
- **The record tiles** the client holds (its tile ring, B28): S4a's `outcrop::structure_map` builds each piece's bands from
  them at any rung — but it samples the outcrop at each material texel's CENTRE, so a coarse texel (rung 10: ~250 m of
  ground, many contacts) reads one point, not the ground's mix.
- **The surface plane** (B178 Q4, approved on the bench's size): NOT BUILT (D-TERRAIN-19 owes it).

## 2. The change

### 2.1 The far shares' rock: the outcrop fold in place of the provinces (S5a)

- Each node's **rock planes**: the share of each drawn rock at the node's surface, `rock_at` sampled 16 × 16 over the node's
  own Catmull–Rom ground (the design's CLOSURE, §5.4), each sample's formation split into its members by `drawn_rocks`
  (sandstone and shale by the sand share, salt and shale by the evaporite share, regolith, gravel) and the basement as
  granite or basalt. Seven kinds: basalt, granite, sandstone, shale, salt, gravel, regolith (limestone stays nought until a
  carbonate law, B235).
- The planes REPLACE the province planes (`FAR_SHARES_VERSION` 2; the record's input word moves with the record's digest).
  Same data class as the approved far shares (what each node's ground IS); no new arm (`ArtifactCoast`'s stream as today).
- **Price [A]:** 7 rock planes against 5 used province planes: ESTIMATE +10–20 % of the 2.17 MB coded. The fold: 8.9 M nodes ×
  256 samples × one `BlockContacts::at` each (a block per node; ~5 µs a point at newland4 after the speed work, S3's 101
  CPU-seconds over ~17 M points) ESTIMATE ~190 CPU-minutes, ~20 minutes on the planet shard's cores, once per world version,
  beside its other first work; 64 samples a node (8 × 8) would cut it to ~5 minutes if the renders show no difference.
- The client's `far_fold` reads the rock planes as the near texels' own rock shares; `province_rocks` there retires.

### 2.2 The coarse texels near the eye: an area fold, not a point (S5b)

Two ways to give a rung 7–12 texel the mix of its ground — **recommendation (b)**:
- **(a) The surface plane** (B178 Q4): the 128 m tile's coarse copies carry each cell's rock shares, folded by the shard when it
  finishes a tile. A fine record change (`FINE_VERSION`), every finished tile again; it covers only solved tiles.
- **(b) The client folds what it holds:** for a texel wider than one 16 m cell, `structure_map` folds the outcrop over the
  texel's footprint (a 4 × 4 sample of its ground) into rock shares — the same arithmetic as 2.1 on the same record, so the
  far shares and the near texels agree by construction. No new data, no re-solve; ESTIMATE 16× the per-texel CPU on the
  coarse pieces only (the builders' idle time, B127).

### 2.3 The hand-over (B233)

Where the client's record tiles stop, a texel's rock comes from the far shares instead of its own fold. Both are the same
16 × 16 / 4 × 4 fold of one rule, so the hand-over is a change of sampling, not of rule; the check is the seam gate's: renders
at the tile ring's edge show no line.

## 3. The slices

| Slice | Work | Ends with |
|---|---|---|
| S5a | the shard's rock fold into the far shares (v2), the client's `far_fold` on rock planes | orbit, 6 000 / 300 km renders before and after |
| S5b | the client's footprint fold on coarse texels | 150 / 50 / 10 km renders before and after; the record ring's edge from 50 km (no line) |
| S5c | the province planes and `province_rocks` retire with S6's version flip (with S4d) | the suite on the owner's word (B74) |

**S5c BUILT 2026-11-24 (B269, after S6 and the advance).** The pairs first, on the moved world: the far rock by the record's rock
planes against the provinces' rocks (`VD_FAR_ROCK=0`) at 10 km, 60 km and orbit over m1030, m1032 and m1036 (`front_renders/
s5_moved.sh`, `pairs_g30far/`): every view complete (none pending or rough; the orbit's far ring now completes, B125), the pairs
0.04–0.21 levels apart in the mean — on this world the provinces' path draws nothing the planes do not. RETIRED: the far shares'
provinces' planes (`FAR_SHARES_VERSION` 3; a stored version-2 fold is folded again at the shard's start), `NodeShares::province`,
the client's `province_rocks` table and its per-province draws, `NodeDraw::Land::province` (the beds' word, read by nothing since
B247), and the run control `VD_FAR_ROCK` everywhere (the far fold, the near texels' record path, the outcrop's pyramid rule).
Tests green (`vd-terrain` far_shares, `vd-client` far_fold / substance / outcrop), clippy clean.

## 4. Open for the owner

1. **Starts after the S4a look:** both halves draw what S4a's rule says; if the look changes the rule, they follow it.
2. **2.2 (b) over (a)** — no new data and no re-solve; (a) stays the route if the client's cost shows in the frame readings.

## 5. Built (2026-11-21, B265's "S5 next")

### 5.1 S5a: the far shares' rock planes (FAR_SHARES_VERSION 2)

- `structure::outcrop::node_rock_shares` folds the outcrop rule `8 × 8` over a node's own square (`NODE_ROCK_SIDE`, a sample
  a kilometre on the home planet; sixteen if the renders show a difference), each sample's rock at the rows' Catmull–Rom
  ground split into its members as the drawing names them (`drawn_rocks`, `drawn_basement`); integers only, shares of
  `SHARE_ONE` by the largest remainders.
- The rock planes carry EACH LAND NODE'S rock (not only the bare nodes'): the near drawing shows rock on its bare part and on
  every steep pixel under soil, so the far mean must be the rock under the whole land. Without the record a node's rock is its
  province's bare rock (`substance::bare_rock`, the drawing's own rule today), so a world without the record draws as before.
  The generator's answer (`substance::node`) is unchanged; the record enters the far fold alone
  (`far_shares::node_shares_with_rock`).
- The planet's shard reads the record tile by tile as the fold touches it (`structure::LazyRecord`, the boot's input word on
  the laws' sample alone touching a few tiles). The client's `far_fold` reads the cell's rock planes in place of its
  provinces' rocks; `VD_FAR_ROCK=0` is the run control (the provinces' rocks, today's far view).
- The province planes stay until S5c (S6's version flip, with S4d).
- **MEASURED on the S2 world (`far_fold`, 9 threads):** the fold 1.3 → 38.5 s, peak 1.8 GB, once per world version (the shard
  boot: landed in 67 s); the record 3.336 → 3.507 MB coded (the rock planes 0.54 MB over the provinces' rocks, ~0.71 MB with the
  record's); the land's rock 92.7 → 78.6 % granite, shale 3.3 → 13.9 %, sandstone 1.3 → 6.5 %, limestone 1.4 → 0 (no
  carbonate law, B235).

### 5.2 S5b: the coarse texels (replaces §2.2's footprint fold, measured first)

`examples/footprint_rock.rs` samples each texel's footprint `4 × 4` (the rows' ground, each sample's own contacts) against what
the texel draws, round m1034, newland2 and newland4 (the S2 world, 16 pieces a rung, the rows' fields):
- rungs 2–9: a texel's stored bands at a pixel's own height are within 0.3–2.7 % of its footprint's mean rock (5–9 % of
  texels past 10 %): the bands hold, no fold needed;
- rungs 10 and up (a piece's ground a level of the PYRAMID where no 128 m tile stands): the bands bracket a ground hundreds of
  metres off the true surface and name rock from under it — **99.5 % / 86 % / 51 % wrong at rungs 10 / 11 / 12 at newland2**;
  at m1034 and newland4 the read failed and no piece had a map at all (the material map's province rocks).

THE CURE, two rules: (1) a texel standing on the pyramid's ground is left unwritten (`outcrop::structure_map`; the shader draws
its nodes' rock); (2) every land node's drawn rock is the outcrop over its own ground (`substance::material_map_at`: the same
`node_rock_shares` the shard folds, from the record tiles the client holds; a node whose record round it is not held yet draws
its province's rocks once, never kept). MEASURED after: rungs 10–12 within 1.8–3.6 % (6–13 % of texels past 10 %); rung 13 and
up read the far fold. No new data.

THE BUILDERS' PRICE (MEASURED, `footprint_rock`, 2 025 nodes round m1034, the record book warm): a node alone 426 µs (its four
stencil blocks and its own gather); as a piece reads them — one gather round the piece's nodes, the blocks kept between them
(`outcrop::NodeBlocks`, the same shares on every node) — 259 µs, most of it the 64 samples. Once per node per world: about 2 s
of the builders' CPU for the ~8 000 nodes a 10 km view sees.

Owed: the renders (today against S5 at 10 km, 60 km and orbit, `s5_all.sh`).
