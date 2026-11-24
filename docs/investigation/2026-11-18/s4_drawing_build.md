# S4, the drawing: the build plan (the world move's design §5.2–5.3; rulings B232, B259, B262)

The game draws the rock from the world's rock record (S2) by each pixel's own height. The old fixed-height beds retire:
`vd_client::substance::BedTable`, the shader's `bed_slot` / `bed_rock` / `province_rocks`, the province word on the material
grid and `sediment_m`. This plan states the data layout with its price, the order of the slices and their checks.

**Marks.** [A] arithmetic or code reading; ESTIMATE not measured.

## 1. What the shader must know at a pixel

The pixel stands on the drawn ground at a height `h` over the ladder radius. The bed table's head already gives it exactly
(`bed_slot`'s eye-relative form: the eye's height over a datum on the CPU, and the pixel's height over the eye's without a
planet-scale number in f32). The record gives, at the pixel's place, the formations' contacts (`structure::Contacts`). The
pixel's rock is the formation whose interval holds `h`, or the basement under the cover's base (`fine::rock::PointColumn`'s
superposition). Two to five contacts lie within the relief one detail texel spans [A: a 16 m cell on a 45° wall spans 16 m
of height; the seam stand's formations are 22 a point, 42 % under 2 m].

## 2. The layout: a STRUCTURE GRID per drawn piece, two arrays

- **Where:** the material grid's own slots (`MATERIAL_TEXELS` 18 a side, one texel per 3.875 columns, a margin texel each
  side), so no new atlas, no new slot bookkeeping. It is the first build. A finer grid for the pieces next to the eye (the
  detail atlas's own 64 a side) is S4b, priced and judged on the renders.
- **`structure_h` (rgba32float):** for each texel, the two contacts round its ground: the nearest contact over the texel's
  ground and the nearest under it, in metres over the ladder radius (f32: 0.5 mm at 8 km). A third and fourth contact, the
  next out each side, too.
- **`structure_k` (rgba8, two layers):** the five bands' rocks, from under the lowest contact to over the highest, each a
  kind (`substance::Material`). The interbedded formation's second kind and its split live in the units (§4), not here.
- **Price [A]:** 324 texels × (16 + 8) B ≈ 7.8 KB a slot; at the atlas's 6 144 slots about 48 MB of GPU memory, against the
  material words' 4 × 4 B = 16 B a texel (31 MB). ESTIMATE of the CPU cost: one `BlockContacts` a node block (the fine solves'
  path, ~10 s for a 128 m tile's 580 000 points, so about 20 µs a texel) — 6.5 ms a piece on a builder's thread.

## 3. The shader

- Each of the four texels round the fragment gives its rock at `h` (its own contacts); the four rocks are weighed by their
  bilinear weights through the existing `add_kind` / `top_two` blend, so a contact crosses a texel border as a slide, never
  a step (B233). At the material grid's size that slide is about one texel wide: S4b's finer grid narrows it near the eye.
- `material_words` reads the structure grid in place of `bed_slot`. A slot with no structure (a world stored without the
  record, until S6) keeps today's path.

## 4. The units inside a formation (§4.1 step 5; B232 Q3: "yes, in S4 as their own look")

- A formation's units are a binned Bernoulli process in its own time coordinate `f = (h − base)/(top − base)`, keyed
  `(seed, age, bin)` by the 32-bit recipe hash the shader computes identically (F4).
- The bins' rate gives the setting's mean unit (Wilkinson's 0.48 m on a platform, NAMED; river bodies the bankfull depth)
  at the age's median preserved thickness: one `u16` a pass in the record's head (about 0.8 KB, inside B232's approved
  record).
- A unit's rock is the formation's coarse member (sandstone, salt where evaporite) where `hash < share`, its fine member
  (shale) otherwise: interfingering, never a node edge.
- Order: S4c, after the formations draw (S4a) and their look.

## 5. The slices

| Slice | Work | Ends with |
|---|---|---|
| S4a | the client's structure words: a record cache by row tile beside the node book, `BlockContacts` per block, each texel's contacts and bands; `structure_h` / `structure_k`; the shader's pick; the old beds kept for worlds without the record | tests (the CPU's pick against `PointColumn` at every texel; a world without the record unchanged byte for byte); renders at B225's stands and heights on the S2 world |
| S4b | the finer grid next to the eye (the detail atlas's own size), priced | pairs at 2 m and 120 m |
| S4c | the units (the head's per-age median, the hash in both hosts) | renders; G-OUTCROP-AGREE (the share of pixels whose drawn rock differs from the CPU's at the pixel's ground, ESTIMATE under 0.1 %, at contacts only) |
| S4d | the retirements: `BedTable`, `bed_slot`, the province word, `sediment_m`, `TexelWords`' bed provinces — with S6's version flip | the suite on the owner's word (B74, B177) |

**S4d, 2026-11-23 (after S6's flip).** The drawing's half BUILT: `vd_client::substance::BedTable`, `BED_TABLE_BEDS`,
`province_rock_word` and the shaders' `bed_slot` / `bed_rock` / `province_rocks` and the material words' bed branches retired
(both ground shaders); the bed block's one live row, the eye's height over the ladder radius that the record's contacts read,
kept as THE LADDER HEAD (`ladder_head_row`, `LADDER_HEAD_ROWS` = 1). `TexelWords` named no province since B247 (`pack` never sets
the top bit; `the_drawing_paints_no_bed_at_a_fixed_radius`). Tests green (`vd-client` substance, `vd-client-render` detail and the
band table), clippy clean; THE RENDER proving no picture change OWED after the advance. NOT retired, the world's half:
`StrataTable::sediment_m` and the row's province word are still read by the game's solves (`fine::refine::BedLaw`: a point
without a column takes its province's bed at the `sediment_m` spacing; the body's draw stream holds `sediment_m`) — removing
either moves the world, so they retire at the next generator change, once every point reads its column.

## 6. S4b measured (2026-11-20): not needed on today's world

`examples/structure_price.rs` on the S2 world's record (the rows' field, 36 pieces round each place): the structure map costs
5.6–12.6 µs a texel (1.8–4.1 ms a piece at 18 × 18; 23–52 ms at 64 × 64, the deep basin the dearest). Every texel holds two real
contacts under its ground and none over it (the ground is its column's top), and NO pair of neighbouring texels has its ground
step past the texel's stored contacts — 0 of 22 032 pairs at the dry basin's deepest tile (3, 12, 2), at newland2 and at m1034,
at rungs 0 and 2: the formations under the ground are thicker than a texel's step on the slopes there. A finer grid would draw
the same rocks at twelve times the builders' cost. S4b is REGISTERED, not built: it reopens if a view shows a pixel reading past
its texel's window (a thin-bedded cliff), with this bench as its measure.
