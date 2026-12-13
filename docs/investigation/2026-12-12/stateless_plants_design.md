# The plants computed by the shard, drawn by the client — design, revision 4 (2026-12-12; rulings B385–B388)

The owner (B384–B385): *"I need a fully seamless experience, so we don't see any tiles loading at all. If we need to use cache - go
for it, but it should not be a seam - all generic and reusable."* — *"Write the design. Also think that the placement law will be used
by physics later, so this law should be readable and reusable."*

**The rulings so far:**
- **B386:** *"All should be computed by shard - we also will use those for interaction and collisions"*; *"Optimise for server use if
  it will be transferred to client"*; B86 item 6 *"Yes, take it on"*.
- **B387:** grass and litter *"Field + client hash"*.
- **B388:** the plants' laws under the generator's fence, every decision in integers (*"Agree"*).

**History.**
- Revision 1 put the law on both hosts and the far pattern on the GPU. Two reviews refuted it.
- Revision 3 moved everything to the shard. A third review checked its server path against the code.
- Revision 4 answers all three (§11). Its one question is ruled (B389), so the design is whole.

## 1. The bar, its scope, and the measured limits

**The bar:** no plant ever seen arriving, on a first visit, during a fast descent from orbit. Two limits apply:
- **Bodies with a solved world.** The bar holds on every body whose 8 km world is solved and stored. Today that is the home planet:
  the other bodies' first solves are parked (B269), take about an hour each, and their far copies 26–53 h (B217). On an unsolved body
  nothing can be early, plants or ground.
- **The safety net stays:** the objects' fade (B382) and the stand-in matched to the finished look (B384 item 1). It is what a player
  sees in the rare case the lead fails, and the gate (§6) counts every time it is used.

**Measured today:**
- **The client places every plant itself.** A 256 m tile takes 0.25–0.45 s on one core once its fields are ready, and 0.83 s median
  while it waits for them. The far tiles come last: the first one came 79 m over the ground.
- **The login at the walker's stand** brings 121 MB: 99 MB of fine levels (90 tiles of 16 m, 40 MB), paced at ~5 MB/s; every tile had
  landed at 44 s (`gateway/artifact.rs:63–75`).
- **The 16 m tiles of a new place** are solved on demand (9–18 s a raw tile) and asked for only where they become visible.

## 2. The architecture

```
 the planet's shard                                          the gateway            the client
 ─────────────────────────────────────────────               ───────────            ──────────
 16 m tiles finished ─► the law's fields (fenced) ──┐         realm cache,           draws only:
 (5×5 raw ring)          the plants (integer        ├─► one tile path ──────►       fields → ground's canopy, grass
                          decisions), stored ───────┘         by distance,           records → meshes, pictures
                          as their own fine form              ahead (§6)             far pattern levels
                              │                                                      disk cache by the record's key
                              └─► physics later: the same records (trunks, rocks)
```

1. **One computation, one owner.** The plants of a 16 m tile are made by the planet's shard once, right after the tile is finished,
   and stored in the realm's store.
   - **Its own form:** a fine form of its own (`Plants`), never decoded eagerly. It is read only to send it, or for physics near
     occupants; decoding the river lists eagerly once took the shard's heap to 20 GB (`fine_source.rs:603–610`).
2. **The key and invalidation.**
   - **The key:** the 16 m tile's own key plus `PLANTS_VERSION`, the climate record's digest, and the charter's and substance words.
     A change to any of them that is not a new world version still remakes the plants.
   - **Reopening:** a 16 m tile remade within its version (`reopen`) remakes the plant tiles within two rings of it.
   - **Built ground never moves (B81 Q8):** once areas are built (edits), a new `PLANTS_VERSION` keeps a built area's plants, as the
     frozen patch keeps its ground. Until then a new law version is a world change.
3. **The client places nothing.** It draws the fields and records it is sent, keeps them in its disk cache by the record's key (B86
   item 8), and derives only what it derives today from the seed (§5).
5. **Destroyed, moved, cut (the owner: "What if rocks can be destroyed?").** The generated plants and rocks are the seed's static
   shape. Anything that happens to one is live state, held by the owning realm and sent as a one-hop diff (SL10), as a dug block is.
   - **Identity.** Every rock has one: its 1 m cell and its index in the cell's Poisson count. A tree's or shrub's is its candidate.
     Removing one never renumbers the others.
   - **A destroyed rock or a cut tree:** the planet's shard records the identity in its edit records (the block store's rows,
     slice 9). The client draws the generated set less the diff, and the shard's physics collides with the same set less the same
     diff.
   - **A rock knocked loose, or the fragments it breaks into:** these leave the generated set by that diff and become live
     occupants, moving by the realm's one law (B143) and crossing realms by the transfer machinery like any entity.
   - **The law's version under edits:** an area holding edits keeps the plants' law version it was edited on (the frozen patch,
     F1; item 2). A diff therefore always names the same rock it named when it was made.
6. **The library.** `vd_terrain::plants` holds today's laws, each stage named and sourced as `forest.rs` is. It answers per tile for
   the shard's batch, and per rectangle for physics. Every plant has an identity, its candidate `(face, cell, k)`, so later edits are
   diffs.

## 3. The law kept, made exact across tiles, threads and faces

The laws stay as ruled:
- B286 old growth and B289's mix;
- B293–B297 Walter's two layers, the seed shadows, and the young round their parents;
- B319–B322 shrubs;
- B327–B330 rocks.

The cures, so that neighbouring tiles on different threads agree at every edge (B233):
1. **The margin.** One global bound, the widest σ any stand can have (tropical 33.98 m), counted in the smallest cell. Today it is the
   tile's own widest σ.
2. **The margins read the neighbours' stored fields,** never a recomputation.
3. **Face edges.** The seed shadows are stored and looked up by chart cell across the 12 face edges; today they are cut there.
4. **Integer decisions (B388).** The kernel terms are rounded to integers and summed in any order. The thresholds compare integer
   draws against quantised shares.
5. **The pins.**
   - The pair correlation of today's `trees_in` against the new query on mixed stands.
   - The same plants under any tile split, order or thread count.
   - The fence move's before/after pairs.

**The foot.** The record holds the 16 m surface's foot, physics' ground. The drawing re-seats each plant on the drawn surface (B329).

## 4. The law's fields on the shard

**The port (B388).** These move into `vd_terrain` under the fence:
- the client's `ecotone.rs`: 20 lines of transcendentals, 49 of `min`/`max`;
- the per-point glue in `try_trees.rs`: 18 and 63;
- `try_rocks.rs`: 6 and 10;
- `vd_client::rocks` (`gamma`, `normal_cdf`);
- the field half of `try_grass.rs`.

The 16 bench switches (`env::var`) leave the library: stored content never depends on a process's switch.

**Each field made a function of the stored world:**

| Field | Today | On the shard |
|---|---|---|
| The run-on | routed over the tile plus a 64-cell (1 km) window, at both levels (`runon.rs:150`; B377's fold on the shard is the same window, `fine/tile.rs:733–757`); a catchment entering from outside is cut, so the canopy steps at tile lines | **NESTED**: the same window, its edges fed with the inflow the coarser level gives (the 128 m run-on, itself fed by the 8 km tree's drainage area, B79 Q3); a finished tile still depends on its eight neighbours only (B85). The step at tile lines is measured on the stands (gate: under one display level of the canopy) before it is called cured |
| Soil capacity and rank | read a one-cell ring "where held" | functions of the stored 3×3 |
| The root zone | memoised by node at the first air asked | a function of the node alone |
| The landslide threshold (B376) | the neighbour tile's whole rank | node data, kept with the node's tile |
| Face edges | the halo, ring and thresholds end there | crossed by `seam::across` |
| The cover share | a cubic B-spline of 4×4 cells, with a 128 m fallback | the B-spline alone |

**The fan-out.** A tile's plants need its finished 3×3, so a first visit to a place solves its 5×5 raw ring: 25 raw 16 m solves at
9–18 s, ~4–8 core-min, before any plant. That enters §6's delivery time and §7's cost.

## 5. What crosses (SL6 approved in principle, B386; each size measured in P0 before it is built)

All by distance on the one tile path (B87/B88), coarse first, ahead (§6). Each part is measured in bytes per tile and per descent
against the measured ~5 MB/s pace.

1. **The fields the drawing reads**, per 16 m cell, interpolated by the client (pairs against today's 4 m lattice):
   - the canopy's cover, kinds and shares;
   - the grass's share, ferns and seasons (`open_at`, `grass_seasons`);
   - the dry share and the river;
   - the shrubs, the bare rock and the floor.

   These replace the client's own planes.
2. **The far pattern.** The very trees' cover and mean top in levels from 8 m, each level sent where the pixel resolves it: 8 m to
   ~18 km at the window's pixel, as today (B364), coarser past it. There is a blend band between levels (W16). It is folded on the
   shard from every tree, the beneath layer included.
3. **The tree and shrub records**, to the pictures' reach (8 km), in 1 km blocks.
   - **Indexed against the RAW candidates** (B83's hashed points, which the client derives from the seed), so the client never runs
     Matérn: the 2 m level for trees, the 1 m level for shrubs.
   - **What each carries:** the quantised height, stem, crown and species, the dead flag, and the canopy share that the variant's
     choice reads (`choose`, `try_trees.rs:1082–1100`). That is ~3–4 bytes before coding. The turn is the candidate's own hash draw.
   - **Estimate:** a forested 16 m tile holds ~0.5–1.5 M trees, so ~2–6 MB before coding. Against the measured 0.44 MB of ground a
     16 m tile, this is the largest part, so P0 measures it coded first.
4. **Grass and litter** (B387): their field crosses (item 1); the client draws the clumps by today's per-cell hash.
5. **Rocks** (Q6): they have no candidates. They are a Poisson count per 1 m cell from a hash, with sizes by the Weibull law.
   - **(a) As grass:** the field crosses, and the client and the shard compute the same rocks from it by the same fenced code (SL10's
     byte gate). The physics then collides with exactly the rocks the client draws.
   - **(b) As records.**

## 6. The lead (B86 item 6)

1. **What exists.**
   - The eye's velocity already crosses: `pose.vel` on the realm's snapshot (`gateway/artifact.rs:643–685`).
   - The gateway extrapolates a straight line: 4 s, 8 views (`FineLead::STATED`).
   - The shard's ask, `ArtifactView`, is a direction and a radius only. The shard serves the views' lists round-robin, all 128 m tiles
     before any 16 m.
   - A view at altitude names no 16 m tiles.
2. **The ask by predicted arrival.**
   - **Where it looks:** the gateway names the ground the eye will reach, not where the eye is. That is the point under the eye plus
     its motion along the ground, over the measured delivery time of a new place (the 25 raw solves, the plants, the transfer).
   - **What it names:** the 16 m tiles and plants there, while the eye is still high.
   - **A descent's column:** the ground point under a falling eye is fixed, so a straight line of the eye's 3D motion misses it.
3. **The order on the shard.** The shard needs each asked tile's time to arrival to serve the nearest arrival first. That is new data
   on `ArtifactView`: an SL6 and wire-arm ask, named here and brought with P3's measurement.
4. **The gate.** Through a first-visit descent, count:
   - the pixels whose plants change between frames other than by the eye's motion;
   - the uses of the safety net.

   The bar is zero.

## 7. The speed for the server (B386)

| Item | Count |
|---|---|
| Trees per forested 16 m tile, today's code (margin ~1.1×) | ~100–200 core-s |
| The fields | ~1–2 core-s a 16 m tile |
| A first visit's 25 raw solves | ~4–8 core-min |

`trees_in` already keeps near lists, group ceilings and a row window (`forest.rs:1136–1451`). The levers left:
- **(a) Bound the draw before `local_at`.** It runs for every kept point (~16 M a tile, `forest.rs:982`), though most candidates fail
  the draw anyway.
- **(b) One shadow build per tile, the points decided on every core.** Blocks would reprocess ~2× their area in margins.
- **(c) Integer flat arrays** (B388).

**Target**, stated in core-seconds: a forested tile's plants within about its ground's own solve time. The wall time per first-visit
descent is measured with the shard otherwise idle.

## 7a. P0's first numbers (2026-12-12, measured)

**What was measured.** `crates/bins/examples/plants_p0.rs` runs today's placement (the game's own `rect_trees`, its shrubs
included) over whole stored 16 m tiles of the home planet, in 64 blocks of 1 km on 10 threads. It names every plant by its candidate
(the feet's largest miss from their candidates: 3·10⁻⁹ m) and codes the records and the fields. `crates/terrain/examples/
trees_in_speed.rs` runs the law alone on a uniform stand, for the profiler.

| A 16 m tile (67 km²) | Forest (NegY 1083 111) | Middle (NegZ 987 461) |
|---|---|---|
| Trees | 4.36 M (650 a ha, the beneath layer included) | 1.54 M (229 a ha) |
| Shrubs | 0 | 0 |
| Placement today | 1 385 core-s (141 s on 10 threads) | 277 core-s (28 s) |
| Tree records coded | 17.0 MB (3.98 B a tree) | 6.8 MB (4.53 B a tree) |
| ... of which the places | 2.9 MB (5.4 bits a tree) | 1.3 MB |
| ... the facts (species, height, stem, crown, dead, canopy, variant) | 14.1 MB | 5.5 MB |
| The fields (the canopy plane's nine parts at 1/255) | 1.2 MB | 1.0 MB |
| The finished 16 m ground, for scale | 0.48 MB | 0.20 MB |

**Where the time goes** (20 blocks of the forest tile, 372 core-s):

| Part | Core-s | Share |
|---|---|---|
| The shrubs' pass, in a forest that has no shrub | 257 | 69 % |
| The trees' canopy share per kept point (the client's B-spline, 11.5 µs a call, 6.5 M calls) | 75 | 20 % |
| The tree law itself (Matérn, the seed shadows, the draws) | 30 | 8 % |
| The ground and the turn | 9 | 2 % |

- **The shrubs' pass** (`rect_shrubs`) reads every 1 m cell's own shrub share wherever a node has a shrub stand. That is a million
  cells a block at ~12 µs, all zero inside the forest (inferred from the call path; the pass was switched off to measure it).
  - **The cure is exact:** where the field's shrub share is nought over the block and its smoothing margin, no shrub can be kept.
  - **It is today's client's cost too:** most of each tree tile's 0.83 s in the descent.
- **The law alone** costs 1.1 µs a cell unclumped and 2.8 µs clumped on a uniform stand. Its profile: the seed shadows' sums 25 %,
  Matérn's thinning 24 %, the candidates' integer directions ~30 % (`isqrt`, `normalise`, `bend`), the row window 9 %.

**THE SHRUBS' CURE, BUILT (B390 "Yes, now").** `Field::shrubs_nought_in` (`crates/client/src/ecotone.rs`): where every 16 m square
the shrubs' cubic B-spline can read over a block is held at half or more with a share of nought, `rect_shrubs` keeps no shrub and skips
the pass. Measured on 12 blocks of three tiles, before → after, with every plant's digest:

| Tile | Before | After | Faster | Digest of every plant |
|---|---|---|---|---|
| Forest (NegY 1083 111) | 245.8 core-s | 66.9 core-s | 3.7× | `c961b979e02cdc49`, the same |
| Savanna (NegY 309 653, 39 trees a ha) | 192.1 core-s | 48.1 core-s | 4.0× | `736dc73874ae5a0a`, the same |
| With shrubs (NegY 1081 127, 20 694 shrubs) | 191.0 core-s | 62.5 core-s | 3.1× | `c1a76cb85a7f81bc`, the same |

The test `a_rectangle_reads_no_shrub_only_where_every_square_says_so` pins the square rule and the spline's reach.

**THE EXACT SUMS, BUILT (B388; `forest::trees_in_exact`, the bench's `VD_BENCH_TREES_EXACT=1`).** The clumping's margin the widest shadow
any stand casts (`widest_shadow_bound_m`, 33.98 m), the seed shadows found across the face edges (`Shadows::bucket_key`), each kernel term
floored to `2⁻⁴⁰` before it is summed. Four new tests: a split under stands of two heights, a face edge's parents, the bucket across an
edge, the bound. On the stored world, the forest tile placed whole in 1 km and in 512 m blocks:

| Forest tile, whole | 1 km blocks | 512 m blocks | One answer |
|---|---|---|---|
| Today's sums | `7029e366db49e817` (4 364 362 trees) | `7ea6949332fee4eb` (4 364 357) | no — a tile-dependent answer |
| The exact sums | `6befe9861c5988ba` (4 364 370) | `6befe9861c5988ba` (4 364 370) | yes |

The forest moves by 8 trees in 4.36 M. The wider margin costs +19 % at 1 km blocks; at the shard's whole 16 m tile under 10 % of the
area.

**The first-visit descent with the shrubs' cure** (desc19on against desc16on, `stripes/b382/pairs_16_19.jpg`): the trees' tiles median
936 → 339 ms, 760 → 1 135 tiles made over the same descent, the 400th tile 75 → 30 s after the first; the far view still flat and stepped
where its far tiles had not come (the owner: "In the far view part of the green was not loaded"; "again steps are visible") — B391.

**What this means for the shard.**
- **The cost.** With the shrubs' cure and the canopy share read from the stored field (a lookup, not the client's per-point law), a
  forested tile is ~100–150 core-s, 6–15× its ground's own solve. The law's own levers (§7 (a)–(c), the candidates computed once per
  cell for all nine neighbours) are still owed for the target.
- **The bytes.** The facts are 83 % of a record. Each one is a function of the tree's candidate (its own draws) and the stand there
  (the field), so both hosts could compute them by the same fenced code, as the rocks (B389). The record then carries only which
  candidates stand: ~2.9 MB a forested tile, and less where coded by layer. That is Q7.

## 8. The fence (B388, ruled)

- **What was ruled before.** The recipe is integer-only (F7). Every other law in the generator runs under its float fence: only the
  operations IEEE fixes on every chip, plus `Gf`'s own `exp`/`ln`/`powf`.
- **What B388 adds.** The plants' laws join them, every decision in integers.
- **The result.** The same plants on every machine and core count, read from the store or computed again. Physics on any server sees
  the same trunks, and the rocks of Q6 (a) are the client's exactly. The forest's last bits move once, shown in pairs.

## 9. Slices

| Slice | Work | Proof |
|---|---|---|
| P0 | the bench: the law as a per-tile server query (§3), under the fence (§4); the split/order/thread/face pins; the pair correlation; the profile and levers (a)–(c); the nested run-on's tile-line step; the coded sizes of §5 per tile and per descent | numbers, and before/after pairs of the forest at B384's stops |
| P1 | the shard: the fields and plants after each finished 16 m tile, their own fine form, the key and invalidation (§2) | the pins; the store's size; the shard's heap |
| P2 | the crossings by distance with their measured sizes; the client draws from them; its own placement retired | renders against today's at B384's stops; the films |
| P3 | the lead: the ask by predicted arrival (the ArtifactView ask, §6) | the gate through a first-visit descent; the films |

## 9a. The build (B391: "Let's do a proper implementation please")

Each step lands whole: tested by its own targeted tests, measured on the bench where it moves numbers, and judged by renders or films
where it moves the picture. The map of today's machinery the steps follow: `fine_source.rs` (the shard's jobs, store, serve),
`built_store.rs` (the fine forms), `fine_ship.rs` and the gateway's `artifact.rs` (the one tile path), `artifact_book.rs` and
`disk_cache.rs` (the client).

| Step | What lands | Proof |
|---|---|---|
| 1 | **The law's fields in the generator.** `vd_terrain::plants::field`: the canopy plane of a finished 16 m tile (Walter's two layers, Cai's green, the cold share, the root zone, the shrubs, the wet marks, the bare rock) as a pure function of the stored world, under the fence (B388). Today's switches stay in the client; the game's defaults are the law. The client's `Field` builds its planes through it (one code). | Each part's bytes against today's client planes on the stored stands (the fence's last bits counted); the plane gate under any build order |
| 1b | **The run-on nested.** The 16 m run-on window's edges fed by the coarser level's inflow, so a catchment entering a tile keeps its upslope area. | The step at tile lines measured before and after; pairs |
| 2 | **The plants' record on the shard.** After a 16 m tile and its eight neighbours are finished, a `Plants` job makes the fields, the trees (`trees_in_exact`, the whole tile), the shrubs (with B390's cure) and the very trees' far pattern (8 m cover and top, its coarser levels). Its own fine form (`FineForm::Plants`, family 20), `PLANTS_VERSION` in its word, `reopen`'s invalidation, `store_prune`'s list. | The record's bytes and the cost per tile on the stored stands; the same record from any job order and thread count |
| 3 | **The crossing.** A `BulkMsg` arm of its own (the gateway's cache reads range forms only), by distance on the one tile path: the fields and the pattern's levels where the pixel resolves them, the standing candidates to 8 km; `PROTO_MINOR` 48; the gateway's cache, serve and minor gate; the client's receiver; the disk cache by the record's word. | The bytes per descent against the ~5 MB/s pace |
| 4 | **The client draws from it.** The ground's canopy from the sent fields (no client plane); the trees from the standing candidates, their facts by the shared fenced code (B390); the far raster from the sent pattern; the grass and the rocks from the fields by the shared code (B387, B389); the client's tree tiles retired. | Renders against today's at B384's stops; the forest's pairs (B388) |
| 5 | **The lead.** The shard's 16 m solve and plants along the eye's predicted path (B86 item 6), the gateway's ask by speed and measured delivery (the arrival time on `ArtifactView`: its SL6 ask with its numbers). | The gate through a first-visit descent: no plant changing but by the eye's motion |
| 6 | **One source at every rung.** Every rung's canopy from the shard's fields and pattern folded from the finest (B227): the stand-in's steps gone. | First-visit and return films |

### Step 1, built (2026-12-12)

`vd_terrain::plants::field` (`FieldLaws`, `LawField::tile_plane`): the client's canopy plane law (the table law of B379) moved whole into
the generator with the game's defaults, under the float fence (`Fenced`: `min`/`max` as comparisons, the transcendentals `Gf`'s). Two
cures in the move: a node's placing threshold reads its own tile on its own face; the shrubs' wet mark is decided on the drawn byte.
`examples/plants_field_check.rs` against the client's own plane on three stored tiles (forest, savanna, shrubs), 262 144 cells each:
every part byte for byte the same — the trees, the open green, the herbs, the grass, the shrubs, their height, the wet mark, the bare
rock — but the shrubs' wet mark (0.09 % and 1.2 % of the cells, where the shrub share is a hair over nought: the decision now on the
drawn byte); the same time (0.2–0.6 s a tile). The client's game path makes its planes through it (`Field::canopy_plane`); the
client's own copy stays for the benches until step 4. Owed: HR5's coverage of the new module (at the base freeze, B177); the kinds'
tables (`shares`) and the per-piece words join the generator with step 4. **Step 1b (the nested run-on) moves after steps 2–3**: a law
change measured on its own, its version bump remaking the stored records.

### Step 2, the law's placement in the generator (2026-12-12)

`vd_terrain::plants::field::Plane` (the canopy plane's bytes with its mean levels: the field every rung reads, a coarser level the
fold of the finer), `LawField::smooth_parts` (the cubic B-spline over the plane's bytes, no fallback), and `vd_terrain::plants::trees::
rect_plants`: today's game path moved from the client's `rect_trees` — each node's stand by its water, each point's share re-tiled at the
plane's smooth share, the clumped law by the exact sums, the shrubs with B390's skip, no plant in a river's water or on a place mostly
wet. `forest::Tree` keeps its layer (`canopy`), the one fact besides the candidate a record carries (B390). Against the client's own
placement (the exact sums) on 8 blocks of two tiles, by the plants' candidates:

| Tile, 8 blocks | Both | The client's only | The generator's only | The client | The generator |
|---|---|---|---|---|---|
| Forest (NegY 1083 111) | 541 897 | 14 | 14 | 53.0 core-s | 23.1 core-s |
| With shrubs (NegY 1081 127) | 255 208 | 15 | 6 | 44.9 core-s | 21.3 core-s |

The few dozen are trees on a decision's boundary (the fence's last bits in the share's logarithm, B388). A forested 16 m tile is ~185
core-s by the generator, ~15–20 s on a shard's threads.

### Step 2, the record (2026-12-12)

`vd_terrain::plants::record` (`PLANTS_FORM`, `PLANTS_VERSION` 1): `make` (the tile's plane and its plants by the law in 1 km blocks),
`encode`/`decode` (the plane's level 0 as ten rasters; each list's row counts, in-row gaps of `x·4 + k` and layers — every stream through
the tiles' adaptive Rice coder); the coarser levels folded again on either host (`Plane::from_level0`). Measured on the stored world
(`examples/plants_field_check.rs --record`, the tile's 5 × 5 held), each record made on one core and read back exactly:

| Tile | Made in | Trees (canopy) | Shrubs | Record | The plane | The trees | The shrubs |
|---|---|---|---|---|---|---|---|
| Forest (NegY 1083 111) | 89 s | 4 364 366 (2 364 619) | 0 | 5 658 KB | 1 214 KB | 4 443 KB | — |
| With shrubs (NegY 1081 127) | 83 s | 1 990 494 (1 066 013) | 47 427 | 3 847 KB | 1 387 KB | 2 377 KB | 83 KB |
| Savanna (NegY 309 653) | 69 s | 280 500 (161 967) | 0 | 1 422 KB | 982 KB | 440 KB | — |

A tree ~8.1 bits (its place and its layer). Against the 16 m ground's 0.2–0.5 MB a tile, the crossing must be by distance (step 3): the
plane's coarser means far (each level a quarter of the last), its level 0 and the plants only near.

### Steps 2–3, the shard's job and the crossing (2026-12-12)

- **The record in pieces** (`PLANTS_VERSION` 2): each plane level its own piece, then the plants; `stored_pieces` slices a stored
  record without decoding it.
- **The shard** (`bins/src/fine_source.rs`):
  - its plants' laws from the climate record and the charter, with the census's one system age as the client's;
  - `Job::Plants` on a 16 m tile a view names whole, once the tiles two rings round it are held;
  - those rings joined to its reasons (the design's "the ring is part of the tile's work"), held whole, never themselves wanting
    plants;
  - `FineForm::Plants` (family 20) under the 16 m word with the plants' version;
  - read back where stored, made on the idle share of the threads;
  - remade two rings round a reopened tile;
  - kept with the finished tiles;
  - a log line of its reading.
- **The push** (`sim/src/stub/fine_ship.rs`, `FineTiles::plants`): each named tile's pieces its need reads — a plane level `k`
  from the need, the plants where read whole — paced as the ground's.
- **The wire**: `BulkMsg::PlantsPart` (disc 12), minor 48, appended (the floor unmoved).
- **The gateway** (`gateway/artifact.rs`): the pieces cached beside the fine records, trimmed with them, served by each session's
  held level (`serve_plants`) from minor 48; a re-drive serves them again.
- **The client** (`artifact_book.rs`): the pieces assembled and held (`ArtifactCache::plants`); its canopy plane is the generator's
  `Plane`, taken from the shipped level 0 where it came (`Field::canopy_plane`); its state reports `plants_pieces`.
- **Live check** at the descent's 2 km stop (the client `client-v22-rb6`, the rebuilt servers), session by session:
  - the shard read its laws (`plants=true`) and named up to 41 tiles whole, every ring held;
  - its records were made two at a time on its lowered threads beside the running client: 177–274 s each (90 s on a quiet core),
    then stored and read back in the next session at once.
  - **Two defects found and cured on the way:**
    - A record job peaked at 6.4 GB (the swap and the disk ran out: the watcher stopped the run). Each gathered point held its
      four whole stands, ~800 bytes, and ~500 000 points a 1 km block left a +383 MB step a block. They are now indices into the
      block's few distinct stands (`forest::Seen`, `interned`/`held`): the same trees, a whole record 7.7 → 3.0 GB peak.
    - The gateway served a whole piece in one beat: a forested tile's 4.4 MB plants piece passed the client link's 4 MB retry
      buffer, was shed and served again every beat (260 full buffers, 19 re-drives) and never came whole. It now goes part by
      part in the beat's budget: no shed, no full buffer.
  - **End to end:** 154 pieces served by the gateway and 154 held by the client at the run's end (`plants_pieces`, the client's
    end state); the client's canopy reads a shipped level 0 where it came.
- **The facts on both hosts (B390), checked:** one block's 70 003 plants named again from their candidates and layers alone by
  `plants::facts` — 0 differ from the law's own.
- **Owed:** the plants' piece to the pictures' reach only (8 km, today where read whole, ~18 km); the disk cache's records; the
  far pattern's levels; the client's trees from the standing lists (step 4).

### Step 4, the client's trees from the records (2026-12-12, B392 "Go")

`try_trees::record_trees`: where a 16 m tile's standing plants came, each tree and shrub of a tree tile is named again from its
candidate and layer (`plants::facts`) on the planes the shard sent (`LawField::hold_plane`: no law run again on the client) and drawn
by the one conversion (`spots_of`); the client places a tile itself only where no record has come. The exact sums are the client's
default now (`VD_BENCH_TREES_EXACT=0` the control), so a record tile and a placed one agree at their edge. A record's blocks run on the
shard's threads (`par::map_in_turn`, sibling fields: the same bytes on any number). Live at the descent's 2 km stop:

| Tree tiles | Count | Median | p90 | Trees |
|---|---|---|---|---|
| From the shard's records | 578 | 25 ms | 278 ms | 621 398 |
| Placed by the client | 661 | 1 278 ms | 3 328 ms | 756 842 |

### The machine's memory, and step 5's landing view (2026-12-12, B393 "Proceed")

- **Memory.** The films desc20–21 were stopped by the watcher (swap ~11 GB, disk under 8 GB; macOS keeps its swap on the disk).
  - A record's blocks on ten threads peak at 5.8 GB (3.0 GB on one). So the shard makes ONE record at a time on at most two
    threads (`PLANTS_RECORD_THREADS`).
  - The client folds a shipped plane once when its level 0 lands (`TilePlants::whole`), shared by every tree job and canopy build
    (each had folded its own copies).
  - The process log (`logs/rss21.log`) shows the swap's climb from 5 to 11 GB during the descent's low part with the client the
    grower, as in desc19. The difference was the room: films then began with 20 GB free, these with 13–15 GB. The debug build
    folder deleted: 31 GB free.
  - desc21 kept the whole descent and 170 of the stand's 450 frames; sent.
- **The landing view** (`gateway/artifact.rs` `landing_view`, `FineLead` `landing_horizon_s` 900 s / `landing_view_m` 2 km):
  where the eye's straight line meets the ground's highest sphere within the horizon, a view 2 km over that place joins the
  session's views. Its tiles are named whole while the eye is still far: the ground solved, the plants' records made (with their
  rings) and both served ahead to the client. No new data (a view like the others). Tested
  (`a_falling_eye_states_a_view_over_its_landing`).
- **Owed for step 5:** the shard's order by arrival (today the views' lists round-robin); a record's speed (90 s a core, one at a
  time); the 16 m solve of unvisited ground (B86 item 6) is the slowest link on a first visit.

### desc22, and step 6's first cure (2026-12-12)

- **desc22** (the landing view on): the whole film ran (25 GB free throughout). 1 239 tree tiles came from the shard's records (median
  13 ms) against 426 placed by the client (median 1 048 ms); 229 plants pieces held at the end. The login's fine ground was whole at
  125.7 s against desc21's 140.2 s.
- **What the descent still showed.** Below 8 km the ground under the eye drew the forest in 128 m blocks before the real trees came.
  - **The cause, read in the code.** The client read a tile's canopy plane only where it held that tile's 16 m ground
    (`Field::canopy_plane`'s middle bit). Everywhere else the coarser level's own law stood, in 128 m squares, even where the
    shard's plane had come. The shipped coarser levels (sent at `k ≥ need` for the far tiles) were stored and never read.
- **The cure** (one source at every rung, B227):
  - The generator's plane may start at its finest held level, the coarser ones folded by the same rule (`Plane::from_level`,
    `Plane::finest`). A far tile's shipped levels are the very folds of the shard's finest.
  - The client keeps the tile's plane from its finest level held (`TilePlants::coarse`) until level 0 lands, and no raw level
    copies.
  - The shard's whole plane is read where the 16 m tile is not held (`canopy_plane`).
  - The far texels, and any texel over a tile whose 16 m plane is not whole, read the shipped folds (`Field::fold_square`).
    Where a corner holds only coarser levels, the reading goes one level coarser for all four corners.
  - Where nothing is shipped, the old reading stands (the 128 m law, the far copies' fold).
  - Tested (the record's plane test; the client's 22 targeted tests).
- **desc23 judged it: the low blocks unchanged.** The pairs by time into the low descent are alike, so the cure above is right
  for the far rungs but was not that defect.
  - **The frame states show the blocky frame's eye only 56 m up.** The blocks are the forest's stand-in at a few metres a block,
    drawn while that place's trees were not built.
  - **The builders fall behind below 8 km.** About 60 pieces a second against 198 → 2 382 pending, frames 100–300 ms; the 16 m
    tiles were held throughout (14 375 → 14 393).
  - **The trees came late.** The plants pieces held stayed 231 from 7 km down to 363 m, then rose to 253 at 190–109 m; the trees
    under the eye showed at ~10 m. The cause: the shard (`FineWork::plants`) and the gateway (`serve_plants`) sent a tile's
    standing trees only where a view read the tile at its finest level (`need == 0`), a few hundred metres round a low eye, while
    the client draws trees to 8 km (their pictures) and its far ring to 18 km.
- **The cure, by distance.** The standing trees cross wherever a view stands within 8 km of the tile.
  - One call on both hosts: `vd_terrain::artifact::trees_within_of_head` with `PLANTS_TREES_REACH_M`, the least distance over the
    sphere with the view's height over the band's top.
  - The views include the landing view, so the landing's trees go ahead while the eye is still high.
  - The shard's `FineTiles::plants` takes the gateway's views; the gateway keeps each session's near tiles.
  - Tested (`the_standing_trees_reach_a_tile_within_eight_kilometres_of_a_view`; the gateway's 294; the tile path's). desc24
    judges it with the servers' logs kept.
  - **Still open:** the builders' backlog itself, and the far ring's 1 km tiles, which the client still places by the law.
- **desc24 judged it: the landing's records came earlier (253 pieces held at 7 km against 231), the blocks unchanged.**
  - **The renders (not the film's frames).** At 527 m the trees stop at a straight edge ~650 m out, the stand-in beyond it; at
    249 m the edge farther; at 120 m trees everywhere. The edge is the near tiles' meshes' reach; past it the trees come from tiles
    that need a record.
  - **The shard's log (kept).** It wanted 41 records, held 22–24, and made about two in the whole run, one at a time on two threads
    (`busy_short` 16–17). Most tiles round the descent had no record; the client placed them itself, ~1.1 s each near tile (181 in the
    low descent's 50 s). The shard also wanted only the tiles a view read whole, in key order, not by distance.
- **The record's speed, profiled** (the forest tile NegY 1083 111, 4.36 M trees, a symbol build of `plants_field_check --record`):
  - `LawField::smooth_parts` and `plane_of` took half the work: each tree point read its 16 squares' planes one map lookup at a
    time (and since this morning's `Plane::side` recomputed per square).
  - **Cured:** each tile's plane once a point (the 4 × 4 squares in at most 2 × 2 tiles) and the plane's side kept. **39.1 → 17.6 s on
    10 cores, the record's digest `d994aa6861dc1162` the same.**
  - Each block's plants cut to their standing words in its own thread (the same digest).
  - **Memory over the reader:** +1.7 GB on two threads (45.9 s), +2.2 GB on four (25.8 s), +3.0 GB on ten (17.1 s). The shard now
    makes a record on four.
  - **Next in the profile:** the seed shadows' sums (`Shadows::intensity`, a third of what is left), the candidates' integer
    directions (~15 %), idle threads at the blocks' tail.
- **The shard's records by distance.** It now wants the 16 m tiles within the standing trees' reach of each view (the landing view
  among them), the nearest first and the views in turn, then those a view names whole. One record at a time, so that order is the
  order they are made in.
- **desc25** was stopped by the watcher (the disk under 8 GB: the store's bench clone had diverged as the shard wrote records, and the
  symbol build). Both deleted with the older films' frames: 22 GB free.
- **desc26 judged both** (`p0/tmpi/pairs_24_26.jpg`, renders paired by height with desc24):
  - **Tree tiles.** Every near tile from the shard's records (1 549, median 11 ms; desc24: 218 placed by the client at ~1.1 s each).
    Far tiles 1 126 from records (median 199 ms) against 113 placed.
  - **The shard.** It held 26 of the 41 wanted records; the plants pieces held 308 at 7 km (desc24: 253).
  - **The ground's builders.** Their backlog peaked at 1 797 (desc24: 2 117) and stood at 617 on the ground (desc24: 1 447).
  - **The pictures.** At 600 m trees fill the view where desc24 drew the stand-in over its upper half; at 300 m a small blurred corner
    is left; at 1.5 km the pattern is finer. 120 m and 40 m are alike.
  - Swap peaked at 10.5 GB with the disk never under 13 GB free; the run went whole.
- **Still open:** the 15 records not yet made when the eye came (their tiles placed by the client or drawn by the stand-in); the
  record's next speed (the seed shadows' sums); the far view's look from 1–2 km; the builders' backlog.

### B395: the plants design finished — the disk cache, the first visit (2026-12-13)

- **The record's next speed, looked at and left.** What remains of a record is mostly the seed shadows' sums, each term a fenced
  `exp` of 13 chained divisions. Any faster form moves a tree's last bits (a world change). The near list could be read in any order
  (the exact sums are integers), but most of a bucket's entries lie within reach, so a window gains little. Left as it stands.
- **The plants' pieces in the player's disk cache** (`vd_bins::disk_cache`). Each `BulkMsg::PlantsPart` piece is kept whole as it
  passes, in the artifact's directory under a name holding the climate record's digest and `PLANTS_VERSION`. A record is made from
  the climate the shard computes, which a new law changes under the same artifact.
  - **Read back by need**, after the ground's own records in a step's budget: each 16 m tile the eyes name, its plane at the
    finest kept level at or under what they read, and its standing trees where an eye stands within their reach (the gateway's one
    call).
  - **Nothing before the climate record is whole** this run.
  - Tested: `the_plants_pieces_are_kept_under_the_climate_and_read_back_by_need`, a new climate naming none.
  - Owed: the gateway still sends the pieces a client holds (no acknowledgement for them; an SL6 ask if the bytes matter).
- **The first-visit descent (step 5's gate).** `plants_field_check --survey` lists the 16 m tiles round a direction that stand on
  land, can hold trees and are not stored. Round today's stand every tile within ~80 km is stored (1 106 tiles); the first unvisited
  spruce is NegY (1076, 109), 80 km off, 1 226 m over the sea. The film `first27` flies from the same login to it with the fine
  solves live (`wr1_live.sh`): the 16 m ground, its rings and the records all made while the eye comes.
- **first27, MEASURED: the first visit is bound by the 16 m solve, not the plants.**
  - The shard named 40–43 unfinished 16 m tiles and solved four at a time. From 11:30:29 its four solves (NegY 1075–1077, 107) never
    ended in the 9.5 minutes left, and no record could start: a record needs its tile and two rings finished.
  - **The same tile alone on the bench** (`l2_speed 3:1076:107`): 46.9 s on one thread, digest `88f5551932d420f4`, at the
    180-pass bound.
  - So in the session the solves were starved about twelvefold. The machine swapped ~10 GB beside the window's client; the solves
    run at the lowest priority (B117).
  - **What it means for step 5:** the arrival-time field would order work that cannot be done in time. A first visit needs the 16 m
    solve made fast (the owed D-SOLVE-SPEED, B358; its rounds stop at the pass bound unsettled) and the machine's memory room before
    any lead helps. The SL6 ask is not brought: no measured gain without them.

### B395: the rocks by the shard's field and one shared code (B389, 2026-12-13)

- **The law moved under the fence** (`vd_terrain::plants::rocks`, the client's `vd_client::rocks` its source, unchanged): Verdian's
  Weibull clasts, Jaboyedoff's energy line and the shadow line (their tangents written once), Lamb's competence, the Lanczos Γ, the
  normal's distribution, each transcendental through `Gf`.
- **The field** (`rock_field`, the shard's, with the plants record). Each 16 m cell of a finished tile gets:
  - its clasts' cover (`1 − e^(−Λ)`, a byte): the joint blocks on gentle bare rock and the talus traced down from the steep bare
    cells within 1 km;
  - its rock kind (its strongest land node's province rock);
  - its channel share (a byte);
  - its channel's least kept clast (mm).
  The bare share is the tile's own plane's ([`P_BARE`], a byte where the client read the soil law's float). The channel share and
  run-on come from the field's soil ranking and run-on plane (`LawField::river_cell`), the runoff from the node's law.
- **The clasts** (`cell_clasts`, both hosts): each rung-0 cell's clasts from the field read at it (`RockFields::at`: the cover
  between the cells' centres, the rest at the nearest cell). Integer hash draws (the client's `mix`, the same words) and the fenced
  Weibull and Poisson give the count, place, size, turn, rank, pick and dither, with the least size the reader's (a mesh
  library's, physics' later).
- **The record**: `PLANTS_VERSION` 3, the rocks' piece `0xF1` (four rasters through the coder). It crosses as the standing trees
  do (within 8 km of a view, the shard's and the gateway's one call), is kept by the disk cache with them, and is held by the client
  (`TilePlants::rocks`).
- **The client** (`try_rocks`): a cell's clasts from the shard's field where it is held round the cell; today's law only where none
  has come. The clasts' placing on the drawn ground, the river and dry tests and the frame are one step for both (`place`). A
  field's arrival remakes the rocks tile (`rocks_word` in its fingerprint).
- **MEASURED** (`plants_field_check --record`): NegY (1081, 127), above the treeline, has its rock field in 5.2 s on one thread,
  55 % of its cells over 5 % cover (granite), 9 637 channel cells, a 476 KB piece (the record 4.8 MB). The forest tile's ring is
  short on the bench's stored tiles (no field there; the shard makes records only with two rings finished).
- **Tested**: the law's values (the client's own tests carried), the clasts' sameness and cover, the field's reading between
  cells, the record's round trip with and without rocks; the gateway's 294, the disk cache's 8, the client's artifact book.
- **The fence's breach found and cured**: `trees_within_of_head` (6b374048) used `f64::hypot` and `f64::max`; now the root of the
  sum and a written comparison.
- **Owed**: the rock field on the record's threads (one thread today); the water tests (`in_river`, `dry_at`) into the shared code
  for physics; the client's old law retired once every tile comes with a field.
- **desc28** (the first film at version 3) ran whole, but the session remade only 3 of the 12 wanted records (96 s and 168 s each
  against 26 s on the bench). The records starve beside the window's client as the first visit's solves did, so the stand drew the
  old law's rocks.
- **The landing's records made ahead** (`plants_field_check --near x,y,z,r --record --write`, the cluster down). Every stored tile
  within 8.5 km of the landing whose two rings are stored got its record from the shard's own code, stored under the shard's own key
  (the 16 m input word mixed with `PLANTS_VERSION`): 25 records, 12–27 s each on ten cores.
- **The port against the old law** (`--rocks-old`, the same tile): cells over 5 % cover 135 544 old against 134 975 new on NegY
  (1075, 120); 143 684 against 143 138 on NegY (1081, 127) — within 0.4 %. The high share (~half the cells) is the law's own: the
  talus spreads from the bare cells.
- **The shrubs' facts cured.** The check named 2 401–56 324 shrubs differing on the shrub tiles, by their heights in the 11th–13th
  digit. `facts::shrub` charted the candidate's direction unnormalised, where the law's pass charts `forest::unit_dir`'s. Now the
  same: 0 differ on NegY (1075, 122) and (1077, 121), 45 610 and 125 231 plants. The records do not change (they hold no facts).
- **desc29** (the landing's records stored): every rock from the shard's field (the old law's talus share 0.0), but 45 594 clasts
  against the old law's 59 696 at the same stand, and two boulders by the trunk missing in the pairs. The cause: the reader read the
  cover between the cells' centres as the cover. Now it reads it as the intensity `Λ = −ln(1 − c)`, as the old law did:
  **desc30: 64 946 clasts, 36 246 drawn (the old law 59 696 and 37 715).**
- **desc30 and desc31 landed under the ground** (−33.6 m, −87.5 m; desc26, desc28 and desc29 at +2.5 m, their eyes within 0.2 m of
  each other).
  - **The pilot log:** at 160 m up the eye came in at 81 m/s (desc29 37 m/s). The readings then froze for ~5 s, and the next one had
    the pilot 3 m from its target with the drawn ground 88 m above it.
  - **The client log:** one frame 6.8 s late at 14:44:29 with 1 908 pieces pending, the terrain's own work 0.1 s of it — the eye kept
    flying through the stall into the hillside.
  - The film's pilot is fragile against such a stall. Its cause at the touchdown (the machine swapping at the landing's memory peak,
    or a main-thread build) is a defect of its own; desc32 runs the previous client to see whether the landing depends on the client.
- **The landing depends on the client: 5 of 5 under the ground with the reading by intensity (desc30, desc31, desc33 with gentler
  braking, desc34 with the rocks' regrouping budgeted, desc35), 2 of 2 right with the previous one (desc29, desc32).**
  - Every bad run froze 3–7 s at the touchdown (1 500–1 900 pieces pending).
  - The rocks drawn at the stand are alike in both (21–31 k against 27 k).
  - The shared reader is cheap: `rocks_speed`, 0.12 µs a cell, 0.89 µs with the clasts, on the rock workers.
- **The profile of the touchdown** (desc35, a symbol build `client-v22-rb15s`, `sample` 20 s from 199 m):
  - The main thread is parked in the pipelined rendering's scope (4 111 of 7 674 samples), waiting on the render thread.
  - The render thread is parked on its systems (6 359).
  - Those systems — the film's own readbacks (`receive_image_from_buffer`, `motion_capture::receive_motion`) — wait in wgpu's
    `device_poll` → Metal's `Device::wait`. **The frame is GPU-bound at the touchdown.**
  - The good run (desc32) also drew 1.2–2.0 s frames from 285 m down; the intensity's denser rock at the cliffs pushes them to 3–7 s.
- **The registered defect: the near ground's GPU frame at a landing is seconds long under the film's capture.** Its passes are not yet
  read (a GPU-side reading owed). The rocks' reading by intensity is the law's (the old law's counts); the rocks' regrouping budget
  stays (bounded work a frame).
- **B396: the GPU cost found.** desc36, the newest client with the rocks off (`VD_ROCKS=off`), landed right (+2.5 m) with no stall
  at the touchdown: its frames under 300 m 84–350 ms, against 1.2–2.0 s in desc32 and 3–7 s in the bad runs. **The rocks' drawing
  is the landing's GPU cost.**
  - Each rock runs its whole mesh's vertices in the vertex stage (its keep and level tested there) in the view and in every cascade
    whose slice its batch's shadow reaches.
  - The meshes hold up to ~6 000 triangles at their first level, and the third level (a tenth of them) was never drawn: a clast
    stood at its second level from 24 px down to its 3 px.
- **The two cuts by law (the look kept):**
  - **Every level by the clast's pixels:** the first to 24 px, the second to 8 px (`ROCK_LEVEL2_PX`, a NAMED INTERIM as the first
    switch), the third under it. In the shader the level's code is 0 near, 1 between, 2 far, 3 one level, 4 a second of two; a test
    holds the constants equal.
  - **A rocks batch casts into no cascade whose texel is wider than its largest clast** (`TreeBatch::size_max_m`; the texel off the
    cascade's own orthographic width over its picture's): a shadow under one texel shows in none of the map's.
- **desc37 judged them.** It landed right (+2.6 m). Its frames under 300 m ran 123–489 ms, one 1.8 s frame at 1 271 pending (before:
  1.2–2.0 s, and 3–7 s stalls with the intensity's denser rock; the rocks off 84–350 ms). The stand's pairs against desc26 (the old
  law) are alike, the boulders by the trunk back. 62 406 clasts, 42 571 instances drawn (a clast between two switches stands in both
  levels' batches).
- **Owed:** the near ground's remaining frames (123–489 ms under the film's capture; the trees' and the grass's share read the same
  way); the 1.8 s frame at the touchdown.

## 10. Questions — all ruled

Q6, the rocks: **"Field + shared code"** (B389). The shard's rock field crosses; the client and the shard compute the same rocks
from it by the same fenced code, checked byte for byte; physics collides with the rocks drawn. §5 item 5 (a) is the design.

## 10a. A new question from P0

**Q7. The trees' facts. RULED (B390): "Computed on both"** — (a) below; a cut, stump, log, regrowth or planted tree is the
shard's live diff by the tree's identity in either option. The shard decides which candidates stand: that is the expensive clumping, and only it crosses.
- **(a) Facts computed on both hosts.** Each standing tree's facts (kind, height, stem, crown, dead, turn) are computed by the client
  and the shard from the tree's own candidate draws and the shipped field, by the same fenced code (SL10's byte gate), as the rocks
  (B389). That is ~2.9 MB a forested 16 m tile instead of ~17 MB. **Recommended.**
- **(b) Every fact sent,** as measured: ~4 bytes a tree.

## 11. The reviews and their answers

**Revision 1** (two reviews):

| Finding | Answer |
|---|---|
| `cluster_intensity` is a weaker law than today's | withdrawn; today's law kept (§3) |
| Costs off by orders of magnitude; GPU placement infeasible and a port | the shard decides (B386); §7 |
| Planes depend on build order, memos, a neighbour's threshold, faces | §4's table |
| Determinism under-scoped | B388, §8 |
| A single cover byte brings back the 16 m beads | §4, the B-spline |
| Physics: identity, faces, memo, bench switches | §2 item 4, §3, §4's port |
| Zero lead | §6 |
| A raster per piece moves the seam to piece edges | world-indexed levels (§5 item 2) |
| Retiring far tiles drops the pictures | the pictures draw from the records (§5 item 3) |
| The flat mean unmeasured; the grid steps uncured | P0 measures; the steps' cause read before P2 |
| The foot contradicts B329 | §3, the foot |

**Revision 3** (one review):

| Finding | Answer |
|---|---|
| The shard's run-on uses the same 1 km window: the tile-line step remains | §4, the nested run-on, measured |
| Nothing stated for missing records; the far rungs' second source; unsolved bodies | §1: the scope and the safety net; §6's gate counts changes |
| The lead under-specified (velocity exists; straight line; no arrival time on the shard) | §6 |
| The port larger than listed | §4's list |
| The store key and invalidation missing | §2 item 2 |
| The fan-out is 5×5 | §4, §7 |
| The record coding: rocks have no candidates; the variant is chosen, not drawn; Matérn on the client | §5 items 3 and 5, Q6 |
| The size baseline stale (121 MB measured) | §1, §5 |
| The cost overstated, lever (a) existing, the real lever `local_at`, blocks cost margin | §7 |
| 8 m levels reach 18 km (B364); a level switch needs a band | §5 item 2 |
| The grass field's words | §5 item 1 |
| The margins must read the neighbours' stored fields | §3 item 2 |
