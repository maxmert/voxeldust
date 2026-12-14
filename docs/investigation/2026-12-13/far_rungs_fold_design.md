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
