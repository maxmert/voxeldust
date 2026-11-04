# The node laws on both hosts, and the ground drawn from them (after B180: "Node laws on both hosts first")

> **What this is.** The owner's choice after ruling B180: the node-scale substance laws the L1a bench runs
> (`substance_bench_L1a.md`) become ONE FUNCTION IN THE GENERATOR (`vd_terrain::substance`, SL10) that the planet's shard
> and every client compute from the 8 km rows the client already holds, and the client DRAWS every material from them,
> blended between nodes. No data crosses, the world does not move, nothing is committed. Marks: MEASURED (this session's
> runs), ARITH, ESTIMATE, UNVERIFIED.

## 1. The composition rule (what a ground pixel draws)

Per node the generator answers seventeen shares (sixteen materials of the manifest plus glacier ice), exact in 1/4 096.
The drawing reads them in three parts:

- **The node's bare-rock exposure** `e` (its rock kinds' share: 1 where the lowering passes `2·P₀`, at the threshold slope,
  or where no rain falls on a body with air; 0 elsewhere) joins the slope's own law per pixel (today's `(S/1.25)²`):
  `rock_any = 1 − (1 − slope_rock)·(1 − e)`.
- **The snow** lies where the slope holds it, as before: `snow = (1 − slope_rock)·word` (the vertices' snow word over the
  climate's line) — on the node's gentle bare rock too. The rock seen is `slope_rock + (1 − slope_rock)·e·(1 − word)`, the
  cover the rest. With `e = 0` this is today's paint exactly.
- **The rock** is the node's PROVINCE's rocks (each a quarter: the bed draw's expectation, until the outcrop rule C14),
  drawn at their mean law colour, the strongest of them textured over its share of the rock (granite over half of the
  basement's; basalt over three quarters of the rift's).
- **The cover** is everything else the laws put there — the weathered rock face (the patchy band), a soil by its weathering
  quarter, the playa's salt, the airless regolith, the ice — at its mean law colour, the strongest textured over its share.
- Every kind not textured is the base colour's untextured remainder at its law colour: the pixel's mean is the
  share-weighted law colours EXACTLY, and where a texture's mips end (the far view) the colour IS that mean. At most three
  textured kinds a pixel, as before (the rock's, the cover's, the snow); one layer named twice is read once.
- **Between nodes** the shares are interpolated bilinearly at each texel of a per-piece grid (sixteen texels over the
  piece's 62 columns plus a margin each side), then filtered between texels by the card — so no colour follows the 8 km
  lattice; the textured KIND is taken at the nearest texel (a kind border is a curve where two shares cross, stepped at the
  grid's texel, at the two kinds' half contrast there). Water nodes and nodes whose rows are not held take no part (their
  weight goes to the land nodes beside); a texel with no land node held draws TODAY'S PAINT (the weathered rock face by the
  slope, the moderate soil) — so beyond the tiles a client holds the picture is exactly the committed one.

## 2. The module (`crates/terrain/src/substance.rs`)

- `Material` (17, the manifest's `kind` words in its layer order, then `glacier_ice`), `kind_word` / `of_kind_word`,
  `rock_material(Stratum)`, `province_rocks(Province)`, `whole(Material)`, `Shares = [u16; 17]` in `SHARE_ONE` = 4 096.
- `SubstanceWords { has_air, age_yr }` (`::of(&SolveWords)`); `trait Rows` (implemented by `Artifact` and `TileCache`:
  `None` for a row not held); `Context { lattice, rows, sea_m, words }`.
- `node(&Context, node, law_water: Option<Gf>) -> Option<Ground>` — `Ground::Land(Node { rise, u_m_yr, alpha, degree,
  soil_m, province, shares })` or `Ground::Water`; `None` where a row the laws read is not held (never a guess).
- The laws' parts, public for the bench and the tests: `weathering_degree`, `soil_depth_m`, `pet_ratio`, `runoff_of_row`,
  `rain_mm_yr`, `temperature_k`, `receiver`, `is_sea` / `is_lake`, `law_water` (the exact sum over every row, Kahn's order)
  and `law_water_of_row` (§3). Every constant is named with its source as the bench had it.
- Fenced float throughout (`Gf`: its own `exp`/`ln`/`powf`), so both hosts give the same bytes; the shares are exact.

## 3. What moved from the bench, and every difference in the census

The bench (`crates/bins/examples/substance_bench.rs`) now calls the module; it keeps only the census, the closed-basin
reading, the N6 readings, Earth's readings and the maps, and takes a sixth argument (`row`, the default, or `exact`).
Runs on the same stored worlds as L1a (digests equal: home `[0xddad33b972ca7ebb, 0xfcb3cec06fe711ba]`, desert, moon).

1. **The desert world and the home moon: unchanged** (every share to the hundredth; MEASURED).
2. **The rise reads the rock's erodibility** (B180 item 1, the macro solve's form). The home planet's U where read moves
   p50 1.02 → 1.08·10⁻³ mm/yr — exactly L1a's own "with the erodibility" reading; the bench now prints the form without it
   as the reading. Bare rock 3.20 → 3.83 % of the land (exact water).
3. **The playa is the closed basin's FLOOR.** L1a called every flat whose water ended in a closed basin playa, however far
   downhill that end lay (a high flat draining 500 km to a pit). The module's floor is the land pit and the flats that drain
   to it ACROSS FLATS (and through lake nodes) — local, so a client can decide it from the tiles under it, and the reading
   §3.1 N5 states ("its floor"). Home planet: playa 2.35 → **0.58 %** of the land; those flats now read the transport-limit
   soil (U unread, `E → 0`).
4. **The law's water on both hosts.** `Q` (rain over the whole upstream area) needs every upstream row; a client holds the
   tiles under its eye. The one node-local word carrying the upstream water is the row's discharge byte — the budget's own
   water — so `node(…, None)` RECOVERS `Q` as `discharge · P/runoff` with the node's own Turc–Pike ratio (exact on a
   headwater node and wherever the climate upstream is the node's own). MEASURED on the home planet, against the exact sum:
   the ratio p10 0.85, p50 0.94, p90 1.04, p99 1.57; **the same dominant material on 94.95 % of the land**, bare rock
   (over half) on one side only 0.56 %; the moves are between neighbouring soil quarters (1.3 + 1.3 + 1.0 %) and at the
   patchy band's edges (0.45 + 0.36 + 0.24 + 0.14 %). Census with the recovery (the game's): soils young 38.86 %, moderate
   16.34, developed 10.20, strongly weathered 26.97; weathered face 2.89; granite 1.74, shale 1.50, limestone 0.67,
   sandstone 0.16; salt 0.58; ice 0.09; bare rock 4.07–6.96 %.

Outputs (scratchpad, outside the repo): `…/scratchpad/sub2/{home_row,home_exact,desert_row,desert_exact,moon_row,
moon_exact}.txt` and the maps `…/scratchpad/sub2/maps/<tag>_{material,soil,rock,weathering,alpha,rise}.png`.

## 4. The client

- `vd_client::substance` (new): `node_draw` (a node's exposure, province rock composition and cover), `NodeBook` (each
  realm's nodes per artifact digest, computed once by the generator's function on the held tiles, `None` never kept; the
  realm's words, stated by the lane with each artifact change from the charter's air and the census's system age
  `HOME_SYSTEM_AGE_YR`, B179 Q1's interim), `material_map` (the per-piece grid, 18 × 18 texels in three RGBA8 words:
  cover colour sRGB + exposure, rock colour sRGB + its kind's share, the cover kind's share + the two kinds), `LAW_COLOUR`
  (the seventeen law colours; a test holds them equal to the manifest's `target_albedo`), `TODAY`.
- `vd_client::detail::DetailMap` carries the material words; `DetailCache` holds the node book.
- `vd_client::ground_lattice::kind_layers` — each material's layer by the sidecar's kind word (`paint_layers` stays).
- `vd-client-render`: three more texture arrays in the detail atlas's slots (144² a page, 24 MB at 96 pages, ARITH),
  written with the map; the material's uniform carries each kind's layer (`kinds[5]`); `ladder_fade.wesl` reads the
  words (two filtered samples and one texel load a pixel) and draws §1. Bench switches 1, 2, 4, 8, 128 unchanged; **16**
  new: the words off (today's paint) inside one login.

## 5. Pairs and price (MEASURED, headless, the slot-8 cluster, clouds off, the textured library `built16`, scale 0.67)

**All three requested stands stand in one rock-dominated belt.** The 3.2 km, 600 m and walker stands (accounts 1000, 1011,
1012) lie within 3 km of each other on the eastern continent's belt, which the laws read as `E/P₀ ≥ 2` — the bench's
`home_rock.png` shows the patch light grey. So the pairs show ONE answer of the laws — the basement's bare rock — not the
range of them; §5.2 adds a soil-mantled stand.

### 5.1 The requested stands (before: the committed `client-m1g`; after: `client-sub1`, the composition's first form)

| Stand | Before | After | What changed |
|---|---|---|---|
| 3.2 km (agent 0) | `subpairs/N_default_before.png` | `subpairs/N_default_after.png` | the moderate soil's brown and the slope's rock become the basement's grey rock to the horizon (its law colour, a mean of granite, slate and marble); no step where the held tiles end, under the haze |
| 600 m (agent 11) | `subpairs/N_h600_before.png` | `subpairs/N_h600_after.png` | the same; the soil texture's 20 m stipple is gone — the rock's textures (1.8–2.7 m) are past their mips at that range |
| walker (agent 12) | `subpairs/N_w2_before.png` | `subpairs/N_w2_after.png` | the cracked soil scan becomes the granite scan at half contrast over the basement's grey; believable as weathered rock at the feet |

(The paths are under `…/scratchpad/subpairs/`. The login to "ground complete" was 4.0 s after against 4.0 / 16.1 / 13.1 s
before — the material grid costs the builders nothing visible.)

### 5.2 Soil stands and the final form (`client-sub2`: the snow on the node's gentle rock, §1)

A second session (the terrain tests sharing the CPU, so its frame readings are not used):
- **A soil plain, 600 m (account 1003)**: `subpairs/M_s3_before.png` / `M_s3_after.png` — the moderate soil's even brown
  becomes the laws' soils: redder and darker (the weathered quarters), and smoother at this range, because the soil scans
  that carry them have 1.3–2.8 m periods against the moderate soil's 20 m (their mips are past at 600 m); the river and
  the relief unchanged.
- **Account 1005** looks over the open sea (`M_s5_*`): no land in view, the sea unchanged — a control.
- **The final form at the three stands** (`M_h600_after2`, `M_w2_after2`, `M_default_after2`): as §5.1's; no snow in view.
- **The switch 16** (`M_w2_words_off.png`): today's paint, the committed walker's picture — the fallback IS the committed
  drawing.

### 5.3 The price of the textured path inside one login (the bench switch 128, folded on its 8 s period, the deferred
prepass's GPU time; both clients in the same session)

| Stand | Committed (`m1g`) on / off / price | After (`sub1`) on / off / price | Committed numbers (earlier session) |
|---|---|---|---|
| 600 m | 8.58 / 6.00 / **+2.57 ms** | 7.71 / 6.10 / **+1.61 ms** | +1.5–1.8 ms |
| walker | 4.86 / 3.76 / **+1.10 ms** | 4.59 / 3.75 / **+0.83 ms** | +1.2 ms |

The textured path costs LESS at these stands: the rock-exposed nodes leave no cover share, so one textured kind is read
where the committed drawing read two (the slope's rock face and the soil). The words' own three reads are outside the blink;
the two clients' "off" phases differ by +0.10 ms at 600 m and −0.01 ms at the walker (within a login's spread) — the
words cost about a tenth of a millisecond at most. Single-shot frame readings (noisy, one sample): 600 m 29.4 → 28.5 ms,
walker 20.5 → 19.9 ms, 3.2 km 23.6 → 22.4 ms.

## 6. Coverage, lint, tests

- **Coverage NOT RUN** (ruling B74: coverage only on the owner's word). The new code is written to HR5's discipline — no
  generic functions (the rows behind `&dyn Rows`), every branch with a test: `vd_terrain::substance` 13 tests (each law's
  published form, every arm of the order of laws, the floor's chain to a pit, a closed lake, a spilling lake, the sea,
  downhill, a missing row and a receiver cycle; the exact water's sum and its cycle count); `vd_client::substance` 8 (the
  law colours against the manifest, the interpolation's water and unheld nodes, the packing, the book's digest and its
  unanswered nodes, the whole path on a moon's tiles with and without air); the lane's words at the artifact, with and
  without a charter. By inspection every region and branch is reached; the owner's coverage run is owed before a merge.
- **Lint**: `cargo clippy -p vd-terrain -p vd-client -p vd-client-render --all-targets -- -D warnings` clean, and the bench's.
  `rustfmt` on each changed Rust file.
- **Unit tests**: vd-client 476 pass, vd-client-render 43 pass, vd-terrain 428 of 429 (93 min; the substance module's 13
  pass). ★ ONE PRE-EXISTING FAILURE, NOT TOUCHED: `fine::tile::tests::a_water_record_carries_its_planes_back_and_its_means_
  count_the_water` (`fine/tile.rs:781`, the water record's encode/decode round trip differs) — no file under `fine/` or
  the artifact changed here; registered for its own look. ★ A PRE-EXISTING FAILURE FIXED IN PASSING:
  `chunks::tests::the_floor_tints_the_sea_by_the_shaders_law` failed on the committed tree — commit a6858a7 moved the
  paints to the law colours and left the test's depths (115 / 223 / 281 m); under the law colours they are 98 / 183 / 285 m
  (ARITH from the function's own constants), and the test now states them.

## 7. What is not done, and why

1. **Beyond the tiles a client holds the ground draws today's paint**, and a piece built before its tiles landed keeps it
   until the piece is rebuilt (§4.2's stated fallback: "steps when a tile lands"). Under the haze at 3.2 km no step showed;
   from orbit the whole disc is today's paint. The cure is the far shares per node (B178 Q5, approved, not built).
2. **The textured kind changes at the nearest texel** of the material grid (a step of 3.9 columns: ~4 m at rung 0, ~62 m
   at rung 4), at the two kinds' half contrast; the four-tap index blend (§6.2) is not built. The colours and shares have
   no such step.
3. **The shard does not run the function yet** (nothing on the server reads the materials), so the byte gate G-SURFACE-SAME
   is not built; the function is fenced (`Gf`, exact shares) and reads only the rows, so it is the same on both hosts by
   construction — a measured gate is owed when the shard reads it (the cell pass, §3.3).
4. **The law's water is recovered, not exact** (§3 item 4): exact needs every upstream row.
5. **The rock kind still follows the province byte** (C14 owed); the province's four rocks are blended between nodes, so
   no square edge shows in colour, but the dry bodies' marine provinces (B180's registered defect) stand.
6. **The laws' soils carry small scans** (1.3–2.8 m periods), so between ~100 m and a few kilometres a soil plain reads
   smoother than the moderate soil's 20 m scan drew it (§5.2); the design's second scale (§6.3 item 10) is the cure and is
   not built.
7. **Coverage** (§6) and the owner's window look.

## 8. Questions for the owner (each with a recommendation)

- **Q1 — The law's water on the client.** (a) RECOMMENDED: keep the recovery from the row's own budget water now (95 % of
  the land the same material as the exact sum) and ship the law's own water byte at the next artifact change — B79 Q3
  already approved it (one byte a node, 8.9 MB, a tile +10 %), so both hosts read it exactly; (b) ship it now (an artifact
  version step: every store re-derives).
- **Q2 — The playa is the closed basin's floor** (the pit and the flats that drain to it across flats; 0.58 % of the home
  land against L1a's 2.35 %). (a) RECOMMENDED: as built (local, and the floor the law names); (b) L1a's every flat whose
  water ends in a closed basin (needs chains of any length, which a client cannot hold).
- **Q3 — RULED B181 item 2 ("Full contrast"): the strongest province rock is textured over the whole rock part at full contrast, the colour the province's law-colour mean.** The question as asked:  (a) RECOMMENDED as built: the strongest province rock textured over its share (half
  on the basement), the others at their law colours — the mean exact and the kind borders soft; (b) the strongest textured
  over the whole rock (full contrast, the others' colours under its pattern).
- **Q4 — The stands.** The three requested stands lie in one rock-dominated belt; RECOMMENDED: add the soil plain of §5.2
  (account 1003) and a stand chosen by the bench's maps on a playa and on a strongly weathered coast to the picture set the
  owner looks at, so a look sees more than one answer of the laws (account 1005 looks over the sea).
- **Q5 — Next.** RECOMMENDED: the owner's window look on this; then the far shares (B178 Q5) so the far view holds the
  materials too; then the second scale (§6.3 item 10) for the soils' small scans, the four-tap kind blend and C14's
  outcrop rule.
