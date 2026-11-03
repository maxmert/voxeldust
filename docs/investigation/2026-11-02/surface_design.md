# The ground's surface — what it is, by law, and how it is drawn, photoreal (ruling B174): the design — DRAFT, revision 2

> **What this is.** ONE design for the whole surface stack of every body: the laws that decide WHAT THE GROUND IS (rock by
> its kind, soil, scree, alluvium, salt, ice, regolith) and WHAT COVERS IT (whether anything lives, the cover's share, its
> life form, its height); the SEASONAL LOOK laid over it (snow, wetness); what crosses a realm boundary; and how the window
> draws it — photoreal material layers with their maps, the ground cover near the eye, and later the rocks and the trees as
> art assets. Ruling B174 (2026-11-02) asked for it ("the drawing is designed as the final textured one from the start";
> "Yes Crimson Desert, hyper-realistic"); documents only, beside the move to Bevy 0.20 (B175); no code until the move
> closes and this design's rulings.
>
> **How it was made.** Four readers (the codebase map; the laws; the open source to port, with every licence read at its
> source; Bevy 0.20.1's and wgpu 30.0.1's sources) → revision 1 → two adversarial reviews (A, the rules and rulings: 4
> blocking, 11 important, 12 minor; B, the technical claims: 4 blocking, 17 important, 4 minor groups) → this revision.
> §13 answers every finding. The notes and reviews stay in the session's scratchpad (`surface/`).
>
> **What revision 2 changes, in short.** (1) THE SHARD COMPUTES THE SUBSTANCE, at the finest level it solves, and folds it
> by rule M into the tile's coarse copies and a far map — revision 1 had the client recompute laws whose inputs only the
> shard holds, and had no exact far view (A-B2, A-B4, B-1f). (2) THE SUBSTANCE IS STATIC; snow and wetness by season are
> a LOOK-ONLY layer (A-B1, B-3). (3) The bare-rock law is the measured exposure by the erosion rate plus the threshold
> slope, benched against today's before it replaces it (B-2). (4) Every law without a published form is OUT until one
> exists (A-I6); sand seas and the ice's history wait for their own law and generator change (B-14, B-15). (5) "The far is
> the near's mean" is now a measured bound with its mechanisms, not a slogan (B-1). (6) The texture chart is the owner's
> choice between a chart-free projection and the face chart, with prices (A-I5, B-6). (7) The sizes, costs and order are
> corrected (B-9 to B-13, B-21). (8) Dry and airless bodies are stated (B-4).
>
> **The marks.** `path:line` (read in today's tree, `ebe1e95`); MEASURED; DOC; [V]/[B]/[M] on a law (checked at its source
> / the record checked, the number second-hand / memory — the laws reader's marks); ARITH; ESTIMATE; UNMEASURED.

---

## 0. THE RECOMMENDATION IN ONE PAGE

**Four ideas carry the design.**
1. **The shard says what the ground is; the window draws it.** The planet's shard holds every input the laws need (the
   solve's uplift and landscape time, the lakes, the crater clock, the drainage of every fine tile it solves). It computes
   the static SUBSTANCE SHARES at the finest level it solves, FOLDS them by rule M (each coarser cell the area mean of the
   finer), and ships them with the tiles. Both hosts' cell pass reads the same shipped words, so the substance a player
   digs is the substance the window draws (SL10), and the far view's shares ARE the mean of the near view's (W16).
2. **The substance is static; the season is a look.** Snow and wetness by season are a drawn layer the shader lays over
   the static shares from a small per-cell season record (K12's three snow layers, B105's "Snow | Paint only", WQ3). They
   never touch the cell pass, collision or placement.
3. **A material turns a share into a look, and keeps its mean.** Each substance kind has a texture set (colour + height,
   normal, roughness/occlusion/porosity) normalised at import so its mean colour is the kind's law colour. The near splat
   shows each kind with a COVERAGE EQUAL TO ITS SHARE (the height blend's threshold inverted per pair), the rest of the
   folded list as an untextured term at its law colour, and the hex-tiling's colour weights by position only — so the
   near view's area mean is the far colour within a measured bound (G-FAR-MEAN in the display picture, the eye's rule).
4. **Cover and objects follow the same rule.** Grass near the eye from art assets (Q6); rocks and trees as art assets
   with their own mesh detail levels; far trees the CANOPY FOLD (no impostors); each closes into the ground's mean colour.

**What crosses** (§4; each an SL6 ask with its size): the SURFACE PLANE beside each fine tile and its coarse copies (a
post-pass over the stored heights, its own version — no height re-solve); the FAR SHARES per 8 km node; the SEASON
RECORD per climate cell (the snow line and the wetness by season); the LIFE WORD from the star system (Q1).

**Where the laws stand** (§3, §3.5): the soil by the soil production law's own transient integral, the bare rock by the
measured exposure (E/P₀ and the threshold slope), scree under the cliffs once a cliff law exists, alluvium by the river
and its bankfull stage, salt in the playas, ice by the ELA, regolith by the crater clock, the cover by the bioclimatic
limits (Earth's plants as a STATED model, Q2). OUT until a published law exists: the joins revision 1 proposed, sand seas
(their wind distribution, roughness, supply and time), the ice's history, the soil's red/yellow beyond the weathering
degree, varnish, pavement, the airless maturity clock.

**The drawing** (§6): texture arrays (16 materials at 2K, BC7/BC5: 256 MiB); a material map per drawn piece beside the
detail map (format, 480 MiB at today's atlas size, ARITH); hex-tiling with an integer lattice split per piece; the
height-coverage blend; normal variance baked into roughness; the fade band blended like the detail map; the far-edge cut
by clip distances (no `discard`); near relief by DISPLACEMENT inside ~50 m bounded to F2's half metre (Q12) — Bevy's
parallax has no depth offset, so contact shadows and the reconstruction would not see it.

**The cost** (ESTIMATE, to be MEASURED by a bench pass before M1): 1–3 ms a frame on gentle far ground, **4–8 ms at a
walker's stand** with snow, cliffs and the fade band, at the window's 0.67 scale on this M4 Pro.

**The order** (§11): the rulings → L1–L4 on the shard during the move (the laws as share maps on three bodies, the
post-pass, the far map, the season record; no Bevy) → after the move M1–M3 (the material drawing, its bench pass first)
→ the outcrop rule before cliffs → grass → rocks → trees (their record first) → the light. **B99 item 3 says the look
comes after the base freezes; this order builds the look before the freeze — Q11 asks to amend it.**

**The owner's questions** (§12): Q1 life; Q2 Earth's plants as the stated model (amends B41/B23 item 3); Q3–Q5 the SL6
asks; Q6 grass under V4; Q7 the textures' source and B107 item 4; Q8 the texture size; Q9 the laws left out; Q10 the
bare-rock law after its bench; Q11 the order (amends B99 item 3); Q12 the near relief and its bound; Q13 the texture
chart; Q14 dry bodies' fine level.

---

## 1. The binding rulings and laws, and how this design treats each one

| Rule or ruling | What it binds here | How the design keeps it |
|---|---|---|
| **SL10** one generator, two hosts, no drift; never a function of time | The substance at a point is the static shape's | The shard computes the shares with `vd-terrain` (one crate); both hosts' cell pass reads the SAME shipped words and turns them into a cell by one integer rule in `vd-recipe` (§5); no season enters (§3.4) |
| **F7/F8** the recipe integer-only, the GPU builds chunks | The cell pass runs on the GPU | The shares enter the cell pass as words, as the province does today (`cell.rs:432`); the per-cell rule is integer (a hashed dither, §5); the GPU self-check's golden boxes include it |
| **SL6** ask before new data crosses | Four crossings | Q3–Q5 and Q1, each with its size (§4) |
| **SL3** a realm draws itself | The planet's look | The planet's shard states its surface; no parent message grows except the life word (Q1, asked) |
| **T9 / B23 / B38** published laws, no caps, no knobs | Every share | §3 names each law; a law without a published form is OUT (§3.5), never a stand-in in a constant |
| **B41 / B23 item 3** proper laws, never Earth | Plants | Earth's plant envelopes are a STATED MODEL, asked as an amendment (Q2) |
| **W16 / B16 / B27** one material at every distance; the eye's rule | The near-to-far hand-over | Shard-folded shares (rule M) + the coverage-preserving blend + the remainder term + G-FAR-MEAN in the display picture (§6.4) |
| **Rule M** (B36 item 6) shares fold, never colours | The pyramid | The shard folds the shares; the window computes colour after the fold (§6.4) |
| **V4 row 9 / R12 / no impostors** | Cover and objects | §7, §8; grass asked (Q6); trees and boulders' collision on the game track (B105 item 4) |
| **Seed and secrecy S1/S5** | What a seed decides | Common substances are LOOK; K12's valuable deposits (salt, potash, bauxite, placers, peat) are live state, never decided here; each new stratum passes the wiki test |
| **B99** the base first; the look after it freezes | The order | Q11 asks to amend item 3 (the look's laws and drawing before the freeze); the shape does not move |
| **B104 / F2** the 16 m ground the finest shape; edits within half a metre | Near relief | Displacement look-only, bounded to F2's half metre (Q12) |
| **B105** V1 (water map), V2 (49 node medians a 16 m tile), Q4–Q5 | Soil, alluvium, ice | The post-pass reads V2's rates and V1's rivers; the surface plane is asked as an AMENDMENT of B105 Q4 (Q4) |
| **B124 / B125** the detail map; the far rungs | The drawing's base | The material map is the detail map's sibling, blended like it across the fade band |
| **B141 / S5-2** the world knows its words; zero tolerance on rung-0 bytes | Versioning | Every input of the substance is under a SURFACE_VERSION and in the world's digest (§4) |
| **B81** no seams | The texture chart | Q13: a chart-free projection (recommended) or the face chart with G-SEAM blocking |
| **HR5** | New Tier-A code | The laws in `vd-terrain`, the per-cell rule in `vd-recipe`, the material map and placement in `vd-client`: 100 %, on the owner's word (B74) |

---

## 2. What exists today (code-verified 2026-11-02)

- **The volume already has substances**: `Stratum`, 21 codes, append-only (`crates/terrain/src/strata.rs:16-42`); the cell
  pass stacks topsoil → subsoil → the bed's rock → bedrock (`crates/recipe/src/cell.rs:437-456`).
- **The topsoil comes from a noise biome** (`vd_recipe::height::biome_of`, `crates/recipe/src/height.rs:431`) — a T9
  defect (K12); the soil depths are per-body constants.
- **The beds' rock is lawful** (each bed's hardness at a fixed radius), but the rock PAIR comes from the nearest 8 km
  node's province (`cell.rs:432`, `artifact.rs:1714-1735`): 8 km squares of rock kind; the outcrop rule (colours design
  C14) is owed.
- **The 8 km rows** carry temperature, rain, aridity, discharge and an ICE bit (`artifact.rs:179-200`); no client code
  reads them.
- **The climate record** (`SeaWind` v9, 2° cells, 16 seasons, raw little-endian words, 3.46 MB on the home planet,
  `sea_wind.rs:37-41`, `:383-412`) holds wind and clouds; no temperature, precipitation or snow; it exists only on a body
  with air, a day, no star lock AND A SEA (`sea_wind.rs:106-108`).
- **The fine levels** exist only where the artifact states a sea (`fine/read.rs:105-112`): the desert world and the moons
  have none (MEASURED, status file). A fine tile holds heights, water levels and a wet share (`fine/tile.rs:301-310`); the
  16 m rate is a node median read back from the joint law and spread by a Gaussian of logarithms (`fine/l2.rs:122`,
  `:145`); the 128 m and 16 m solves are the joint law's steady state, every slope held under tan 35°
  (`fine/l1.rs:431-447`) — so `E ≡ U`, smooth at node scale, and no cliff law or HAND exists.
- **The seasons chain** gives per season and cell the temperature, wind, Priestley–Taylor evaporation, rain, the
  available energy and the sunlit shortwave (`seasons/chain.rs:176-201`); the longwave, sensible and latent fluxes exist
  only in the parked two-layer bench (B173).
- **The drawing**: one `ExtendedMaterial<StandardMaterial, LadderFade>` per realm and rung, its fragment in Bevy's
  DEFERRED prepass by default (B130; `ladder_fade.wgsl:52-61`); colour a three-entry table (`:290-293`); the rock share
  `(S/1.25)²` per pixel (`:121-124`; B97 made the 16 m law's threshold tan 35°, the shader still reads 1.25); snow a 0/1
  test against a dry-planet freezing line (DEFERRED 🟥); roughness 0.95; an unconditional far-edge `discard`
  (`:900-902`); the only textures the detail atlas (96 pages × 64 slots, 64 KB + 16 KB a slot = 480 MB,
  `client-render/src/detail.rs:36-40`); seven samplers in the material's layout, the forward sea sharing it.
- **Coordinates**: piece-local f32 around an f64 origin; every piece shares the realm's orientation
  (`terrain.rs:5080`); the integer `ChunkKey` on the CPU; each vertex carries its detail slot (`ATTRIBUTE_DETAIL`); MeshTag
  already carries the arrival clock (`ladder_fade.wgsl:152-154`).

---

## 3. THE LAWS — what the ground is, and what covers it

All of §3 runs ON THE PLANET'S SHARD, in `vd-terrain` (`Gf`, the fenced f64 — deterministic on every CPU; the GPU never
runs it, it reads its words), at the finest level the shard has solved for the place: the 16 m tile, else the 128 m tile,
else the 8 km node (§4.2's fold). The output is static: no season, no tick.

### 3.1 Per node (the climate's scale)

| # | Output | Law (calibration body) | Inputs (all on the shard) |
|---|---|---|---|
| N1 | The bioclimatic indices: GDD₀, GDD₅, the coldest and warmest season, the tree line's season (daily mean over 0.9 °C, ≥ 94 days, mean ≥ 6.4 °C) | Paulsen & Körner 2014 [V] (376 treelines). The thresholds are DAILY: the season's mean is spread by the day's own cycle from the almanac (the told spin and the sun's path) — a law; the synoptic spread is OUT until the storm list's statistics exist | The seasons chain lapsed to the node's height |
| N2 | The water balance: α = AET/PET, the dry season | Manabe 1969's bucket [B]; the field capacity from the node's soil depth (N4 → N2 order stated) | The chain's rain and its evaporation as PET (Priestley–Taylor is potential) |
| N3 | The weathering degree `W/(χ·e)` (thin grey to deep leached) | West, Galy & Bickle 2005 [V] (χ 0.08; K 2.82 t km⁻² yr⁻¹, a 0.37, b 0.73, E_a 63 kJ/mol) | The node's rise U (the solve), runoff (the row), temperature |
| N4 | The node's soil depth (for N2) | §3.2 S1 at the node's U | U, the landscape's time t_L (the solve's `raise_yr`) |
| N5 | Playas and salt crust | The lake budget (W11, built): a closed basin's terminal lake smaller than its floor leaves playa; the crust where the lake record says the floor is evaporative (the groundwater depth law OUT, §3.5) | The lake record (server-side, B121) |
| N6 | Airless regolith depth | Shoemaker & Morris 1970 [V] with the generator's crater production (Neukum, built): the excavation depth at the overturn diameter; the Moon calibrates | The crater clock (`craters.rs:313-372`) |

### 3.2 Per point (the finest level solved)

| # | Output | Law | Inputs |
|---|---|---|---|
| S1 | **Soil depth.** `h(t) = h₀·ln[P₀/E + (1 − P₀/E)·e^(−E·t/h₀)]` — the soil production law's own transient solution (tends to `h₀·ln(P₀/E)`; `h₀·ln(1 + P₀t/h₀)` when E → 0), never `P₀·t` | Heimsath et al. 1997 [V]; P₀, h₀ Earth-calibrated constants of the law (their climate scaling OUT, §3.5) | E = U (the steady state's own lowering), t = t_L |
| S2 | **Bare rock.** The MEASURED exposure in eroding landscapes rising with E/P₀ (patchy soil to ~2·P₀; DiBiase, Heimsath & Whipple 2012 [V]; Heimsath et al. 2012 [V]) — the node-scale part; AND the THRESHOLD-SLOPE regime: where the solve's link stands at its own tan 35° (`fine/l1.rs:442-444`) the ground is mass-wasting and its soil thin and patchy — the local part, read from the heights | DiBiase 2012; the solve's threshold | U/P₀ per node; each link's slope against tan 35° |
| S3 | **Scree.** OUT until a cliff law exists in the fine solve (every slope is clipped at 35°, so there are no faces). Then: a repose apron under each face, its volume the face's retreat | Kirkby & Statham 1975 [B]; Hales & Roering 2005/2007 [B] | — |
| S4 | **Alluvium.** The meander belt of each carved river (B105 V1) and its floodplain under the bankfull stage `H_bf = 0.382·g^(−1/5)·Q_bf^(2/5)` (gravity explicit); Q_bf from the seasons' runoff — the Q_bf/Q̄ relation OUT until a law (the bankfull belt alone meanwhile) | Parker et al. 2007 [V] | The water map (V1), the heights, the tile's discharge |
| S5 | **Wetness (static part).** The topographic index `λ = ln(a/tan β)` from the tile's own drainage; the deficit from N2. TOPMODEL's `m` is a per-catchment number with no law → the static wetness uses λ's RANK within the node (a published use of the index), the scaled deficit OUT | Beven & Kirkby 1979 [V] | The tile's drainage area and slope (the post-pass computes the area) |
| S6 | **The shares** (sum to one): bare rock of the bed's kind, soil (its kind by N3), scree, alluvium, salt (N5), ice (the ELA, built; B105 Q5's thickness), regolith (N6) | — | S1–S5, N3–N6 |
| S7 | **The cover**, where the body carries life (Q1): its share by Liebig's minimum of the water term (N2's α against BIOME1's limits), the tree line's season (N1) and the soil-mantled share (1 − rock − salt − ice); its LIFE FORM by BIOME1 (Prentice et al. 1992 [V]; Table 1 read before building); its HEIGHT `H = 19.3 + 0.077·(P − PET)` m (Klein et al. 2015 [V]); its density by the Miami model (Lieth 1975 [B]) — all Earth envelopes, used as the STATED model (Q2); the hydraulic height ceiling's 1/g scaling OUT (an inference) | §5 of the laws reader | N1, N2, S1, S6 |

**Example.** A 16 m point on a granite bed in a temperate belt whose node rises at U = 0.2 mm/yr (P₀ 0.05 mm/yr, h₀ 0.5 m,
t_L 30 Myr): S1 gives h = 0.5·ln(0.25 + 0.75·e^(−12 000)) ≈ 0.5·ln 0.25 < 0 → no soil from production alone (E > P₀);
S2's exposure at E/P₀ = 4 gives mostly rock, patchy soil in hollows; a gentle slope on a node at U = 0.02 mm/yr gives h =
0.5·ln(2.5) = 0.46 m of soil, rock only where a link stands at tan 35°.

### 3.3 What the volume reads (B99 step 4's substance half)

The cell pass (`vd-recipe`, both hosts, CPU and GPU) reads, per column, the shipped SHARE WORDS of §4.1 as inputs, as it
reads the province word today. It turns them into ONE stratum per 1 m cell by an integer rule: the soil depth from S1 sets
the topsoil and subsoil thickness; within a mixed surface cell the kind is chosen by a hashed dither on the cell's integer
address against the cumulative shares (so the area share of each kind over many cells equals its share — rule M at rung
0); bed rock below. **The world's SHAPE does not move; the top of the volume does, once, under SURFACE_VERSION** (built
ground keeps its frozen patch, F1).

### 3.4 The seasonal look (never the substance)

- **The snow paint.** Per climate cell and season, the shard states the SNOW LINE (the height above which snow lies that
  season) and its edge width, from a surface law on the chain's existing fields — the temperature with its daily spread
  (N1), the sunlit shortwave at the snow's own albedo, the wind, the precipitation. THE SNOW LAW IS ITS OWN BENCH STEP (L3):
  the energy form needs the downward longwave (e.g. Brutsaert 1975 with the cloud cover the record already holds) and the
  bulk sensible flux with a named coefficient at a surface held at or under 0 °C — not the parked two-layer fluxes. Until
  it passes, the paint is the season's freezing line lapsed (the B75 interim, its dry-planet defect cured by the record).
- **The wetness paint.** The static index (S5) times the season's water (N2's bucket by season).
- **The drawing** evaluates both in the shader from the per-texel static words and a small per-cell season buffer, so no
  piece is rebuilt when the season moves (B-12). Lying snow from live weather stays B35's weather step.

### 3.5 OUT until a published law exists (each named; Q9)

The climate scaling of P₀ (revision 1's join of two laws); TOPMODEL's scaled deficit; the bankfull-to-flood ratio and
Q_bf/Q̄; the hydraulic height ceiling's gravity scaling; the soil's red/yellow beyond the weathering degree; desert
varnish; desert pavement; the groundwater depth (Fan et al. 2013 is a regional solve: a later global step); volcanic ash
(no vents); the airless maturity clock; icy-moon gardening; **sand seas** (they need the wind's distribution — the
season means sit under the Shao & Lu threshold on a calm planet, B148 — a roughness length, a supply law at 8 km and an
integration time tied to the landscape's time; sand appears meanwhile only where a sandstone bed outcrops and on the
128 m beaches and deltas the Shields competence already builds); **the ever-glaciated till** (the solve keeps only the
final ice; recording the ice's maximum is a generator change and every first solve again — joined to the next generator
change).

---

## 4. WHAT CROSSES (the SL6 asks), and why the client cannot compute it

### 4.1 The surface plane (Q4) — a post-pass, its own version

- **What.** For each cell of each solved fine tile: the soil depth (one byte, logarithmic) and the share words of S6–S7
  packed (the two strongest substance kinds, their split, the remainder's mean kind, the cover share and form: ~3 bytes),
  coded by the tile's adaptive Rice coder beside the heights, and its COARSE COPIES (rungs 8–12) folded by rule M (B116's
  pattern: the wet share and mean surface are folded there today).
- **How it is made.** A POST-PASS over the stored finished heights (the drainage area, the threshold links, the rivers'
  belts, the node rates of V2), under its own `SURFACE_VERSION` like `L2_VERSION` (`fine/tile.rs:63-71`) — no height
  re-solve, no FINE_VERSION bump. ESTIMATE: +10–25 % a tile (a smooth plane costs 1–2 bits a cell under the coder; a belt
  tile is ~420 KB) — MEASURED on the bench (L2) before the ask is final.
- **Why.** The inputs (U per node, t_L, the drainage, the lake record) are the shard's; recomputing them on the client is
  the client's own solve (refused by B86). **It AMENDS B105 Q4** (which shipped only the 49 node medians, ~100 B a 16 m
  tile, for the soil) and refines B104 item 2's "costs no solve and no download" for the surface.
- **Without it:** the soil and rock by slope alone (today's interim); no exact far view.

### 4.2 The far shares per 8 km node (Q5)

- **What.** Per node, the folded shares of what lies under it (the same ~3 bytes), in a SURFACE TILE beside each 64×64 row
  tile: 4 096 × 3 B = 12 KB raw a tile, ~27 MB raw for the home planet's ~8.9 M nodes (ARITH), Rice-coded; a NEW bulk
  data class (an SL6 row and a wire arm — not "the existing tile path").
- **How it is made.** Where the node's fine tiles are solved, the fold of their planes; where they are not, the node-level
  laws (N-items, S1–S2 at node scale) with K12's expected shares under the variance the node drops (a closure calibrated so
  that the fold equals the fine tiles' where both exist — MEASURED on the bench, L2). When a tile lands later its fold
  replaces the closure under the 0.5 s arrival ramp (P9) — the same completeness rule the heights already follow (B86).
- **Without it:** the far view reads the 8 km closure computed on the client from rows it holds (temperature, rain,
  aridity) — and steps when a tile lands.

### 4.3 The season record (Q3)

- **What.** Per climate cell and season: the snow line and its edge width (2 bytes), the season's water (1 byte): 16 200 ×
  16 × 3 B ≈ 0.78 MB raw (ARITH), as the climate record's version 10 on the existing `ArtifactWind` arm; the record has
  NO CODER today (3.46 MB raw), so a coder for the whole record (the adaptive Rice the tiles use) is part of the step.
- **Why.** The seasons chain runs on the shard (B109); the client holds the annual rows only.
- **Dry bodies.** The record is computed only on a body with a sea today (`sea_wind.rs:106-108`); the season record needs
  air and a day, not a sea — so its gate widens for this record (the clouds' and the waves' parts keep theirs).

### 4.4 The life word (Q1)

One charter word from the star system to the planet (B140: the parent computes the charter): none / microbial crusts /
land plants. It enters B141's solve-words digest (a body's words change → that body re-solves its SURFACE post-pass only,
not its shape).

**Versioning.** The plane, the far shares and the season record carry `SURFACE_VERSION` and the climate words they read;
the world's digest (B141) includes them, so a climate change that moves a substance is a stated world change, never a
silent one (A-I1). **The base cannot freeze before the climate's re-solve is ruled** (B159 item 3) — stated as a risk to
B99 step 7.

---

## 5. THE CONTRACT

- `vd_terrain::surface::substance(shard inputs, level, point) -> Shares` — the shard's one function (§3.2), static.
- The SHIPPED WORDS (§4.1, §4.2) — what every host reads.
- `vd_recipe::cell::surface_stratum(words, cell address) -> Stratum` — the integer per-cell rule (§3.3), on the server's
  CPU, the client's CPU and the client's GPU; G-SURFACE-SAME compares the three.
- `vd_client::surface::look(words, season record, season, point)` — the drawing's seasonal layer (§3.4), client-only.
- The server's queries (dig, the walker's footing, collision's friction by substance — the collider slice, WQ3 (b))
  read the cell's stratum, never the look.

---

## 6. THE DRAWING — the materials

### 6.1 The material set

- **Sixteen materials to start**: six rock groups by the strata (basalt/gabbro; granite/andesite/quartzite; sandstone;
  limestone/marble; shale/slate; a weathered rock face), four soils by the weathering degree, gravel/scree, alluvium/mud,
  sand (beaches, deltas, sandstone ground), salt crust, ice; snow as the season layer's own material; regolith on airless
  bodies. A continuous law tint (the weathering degree within a soil) multiplies the normalised material, so four soil
  materials do not draw contour lines (B-24).
- **Each material**: colour + height (BC7), normal (BC5), roughness / occlusion / porosity (BC7, with the normal map's
  lost variance baked into the roughness mips — LEAN — because BC5 rebuilds z at unit length and Toksvig cannot read it,
  B-8), 2 048² with full mips: **256 MiB for 16 at 2K, 1 GiB at 4K** (ARITH). BC1–7 on the M4 (VERIFIED in wgpu 30's
  feature table); three `texture_2d_array`s of 16 layers (2 048 layers and 96 textures a stage allowed, VERIFIED).
- **Samplers.** Metal allows 16 a stage (`wgpu-hal-30.0.1/src/metal/adapter.rs:1418`) and the material already declares
  seven, the forward sea sharing the layout: ONE repeat, trilinear, anisotropic sampler serves every array; the material
  map is read with `textureLoad` (B-11). The pipelines' sampler count is dumped on the M4 before M1.
- **The import tool** (offline, Rust, Tier-B, in the tree): read the source maps; MIPS BY A 2×2 BOX IN LINEAR LIGHT with a
  WRAPPING edge (Lanczos3 shifts means; B-22); measure the colour map's mean; scale it to the kind's law colour with a
  non-clipping remap for bright kinds (snow, salt); check the normal map's mean is +Z; COMPRESS (BC7/BC5 through `ctt` or
  `intel_tex_2`, MIT/Apache, called directly — Bevy's saver is tied to its asset processor) and VERIFY THE DECODED MEAN OF
  EVERY MIP; build the pair tables (§6.4); write KTX2 + zstd arrays.
- **The law colours.** Rocks from measured reflectance spectra (USGS splib07, Kokaly et al. 2017 [V]) folded to the
  window's three bands ONCE — the paints stay albedos and the light carries the star's colour (the colours design's one
  convention; the band-weighting correction `∫ρSx̄/∫Sx̄` only, never a second tint, A-minor 4, B-24). Soils: from the
  weathering degree (§3.5 leaves the rest out).

### 6.2 The material map (per drawn piece, beside the detail map)

- **Per texel** (32 bits): two 4-bit kind ids, their visible split (8 bits), the remainder's kind (4 bits), the
  remainder's share (6 bits), the static wetness index (6 bits). The cover share rides the grass's own buffer (§7).
- **Built by the client** from the shipped plane (§4.1) at the fine level and its coarse copies, on the detail map's worker
  pool; read with `textureLoad` and a FOUR-TAP index blend (Terrain3D's, MIT) so kind borders do not follow the lattice
  (G-GRID); BLENDED ACROSS THE FADE BAND as the detail map is (B124 item 1), so a rung swap moves nothing.
- **Memory**: 4 B a texel at both levels = 480 MiB at today's atlas size (ARITH, B-12) — a smaller page or a shared atlas
  measured at M1.
- **The per-piece words** (the lattice split of §6.3) live in a storage buffer indexed by the detail slot every vertex
  already carries (MeshTag holds the arrival clock).

### 6.3 The pixel

1. **The lattice split (B-5).** Per piece and per material period P, the CPU computes in f64 the hex lattice's INTEGER base
   id (i32×2) and the small fractional skewed offset (f32×2); the shader forms hex ids `floor(local_skewed + frac) +
   base_id`, rotates about the hex centre in LOCAL coordinates and hashes the GLOBAL id (an integer PCG2D, never `sin`) for
   the random rotation and offset. Exact across pieces and rungs; no float ever holds a planet-scale number.
2. **The chart (Q13).** RECOMMENDED: CHART-FREE — the gentle ground projected in the body's own frame (the two planes the
   radial leans on most, Quilez's biplanar weights) with the per-axis integer split, and a variance-preserving blend
   `μ + Σw_i(c_i − μ)/√(Σw_i²)` where projections meet; continuous everywhere, no edge, no corner; ×2 fetches over the
   regions where two projections blend. ALTERNATIVE: the cube face's own (u, v) with the variance-preserving cross-fade at
   the 12 edges, a three-lattice blend at the 8 corners, and G-SEAM a BLOCKING gate — cheaper, a seam risk by construction
   (B81, B107's "no chart"). The face (u, v) is also not uniform in metres (the bend shears cells ~30° near a corner; B-5).
3. **Cliffs.** Side projections with the RADIUS as one axis — `(dot(p, e), r)` for the body axes e most perpendicular to
   the radial — so strata are horizontal by construction and follow the beds' constant-radius boundaries; the hex
   rotation off (or a law angle) for anisotropic materials (bedding, ripples by the wind, striae).
4. **The coverage-preserving height blend.** For each pair the import tool tabulates the threshold `b'(s)` at which the
   height blend shows kind 1 over exactly the share s of the area (the inverse of the pair's coverage curve), and the
   VISIBLE MEAN COLOUR of each kind at that s (height and colour correlate: crests bright, crevices dark; B-1c) —
   ~120 pairs × 64 × 2 × RGB16 ≈ 90 KB; the same for the snow and wetness overlays.
5. **The remainder** (the third and later kinds of the folded list) is drawn near as an UNTEXTURED term at its law colour
   and share — one constant, no fetch — so the near splat's mean holds every share (B-1a).
6. **Mip-aware convergence.** As a material's height map loses variance with the mip, the blend weights move toward the
   tabulated ones (a per-material table of height variance per mip), so the intermediate distances do not drift (B-1d).
7. **Hex weights by position only** for colour (`g_fallOffContrast = 0`); the luminance weighting biased the near mean
   bright (B-1e).
8. **Normals** composed as surface gradients (Mikkelsen's framework, MIT); **roughness** from the LEAN-baked mips, plus the
   hex blend's normal spread and the detail map's sub-pixel variance (from its two levels' difference).
9. **The season layer** (§3.4): snow by its height-aware mask `saturate((amount − height)·k)` gated by the detailed
   normal's up-facing part against the realm's own gravity "up" (P12), `amount` from the season record and the point's
   height; wetness by Lagarde 2013's formulas [V] (diffuse × `lerp(1, lerp(1, 0.2, porosity), wet)`, gloss raised, F0
   unchanged).
10. **A second scale.** The same normalised material at a larger period fades in at mid distance (Terrain3D's dual
    scaling, MIT) — the mean kept exactly, the 16 m-to-kilometres band not bland (B-25).
11. **The default path is deferred** (B130): the textured code lives in the deferred prepass and writes the G-buffer, which
    holds one 8-bit roughness, a 24-bit normal and the base colour as 8-bit gamma 2.2 — no second specular lobe, no snow
    subsurface; G-FAR-MEAN's "one level" sits at that quantisation floor.
12. **Overdraw.** The far-edge cut moves from `discard` to `@builtin(clip_distances)` (`CLIP_DISTANCES` on Metal,
    `wgpu-hal-30.0.1/src/metal/adapter.rs:1218`), so Apple's hidden-surface removal works and an overdrawn fragment does
    not pay the texturing (B-9).
13. **The mip bias.** `textureSampleGrad` ignores the sampler's bias; the reconstruction at 0.67 needs its bias applied
    to the derivatives (FSR2's log₂(0.67) − 1 ≈ −1.6), measured on the eye's rule (B-23).
14. **The cost** (ESTIMATE, B-9): typical near pixels 30–45 fetches, worst 70–100 (the four-tap, two kinds of each fade
    level, snow, cliffs, the edge band); 1–3 ms on gentle far ground, **4–8 ms at a walker's stand** at the window's 0.67
    scale. The bench pass (M1's first item) MEASURES the walker at 1.7 m, a snowy cliff, a fade band, and the overdraw
    from the pipeline meter, before the build goes on.

### 6.4 The far end — the near's mean, measured

- **The shares are folded by the shard** (§4.1, §4.2), so a coarse texel's shares are the area mean of the finer ones —
  not point samples from coarser data (B-1f, A-B4).
- **The near splat's area mean equals Σ share × visible mean colour** by §6.3 items 4–7; its mips converge to that.
- **The far colour** is computed from the folded shares with the same tables. What remains non-linear — the visible mean
  colour's dependence on s through the fold (a small term once the coverage is linear) and the season masks — is MEASURED,
  not assumed.
- **G-FAR-MEAN**: at every hand-over the near splat's area mean against the far colour, in the DISPLAY picture (B27), under
  the eye's rule (half a level, one in ten thousand past three); measured across a flight and at the stands, at a low sun
  as well (G-SHADE-NEST: normal-mapped shading's mean against the far shading under the geometric normal at 12°–18°).

### 6.5 Near-eye relief (Q12)

Bevy's parallax only offsets the texture coordinate (no depth offset, mip 0 only; `bevy_pbr-0.20.1/src/render/
parallax_mapping.wesl`), so contact shadows and the reconstruction's motion vectors would not see the relief, and its cost
is ~96 dependent fetches a pixel over ~43 % of a walker's screen (B-10). RECOMMENDED instead: **DISPLACEMENT** — a finer
drawn grid within ~50 m of the eye displaced in the vertex stage by the blended material heights (look only; correct
depth, motion vectors, contact shadows and silhouettes), its amplitude bounded to F2's half metre so what the player sees
stays within the tolerance of what the player stands on (V1 item 5). Priced against POM on the bench. (Mesh shaders do
run on Metal through wgpu-hal 30 — `metal/device.rs:1545-1556` — but nothing here needs them.)

---

## 7. THE GROUND COVER — grass near the eye

- **Under V4 (Q6).** RECOMMENDED: grass clumps and blades from the art library (Poly Haven's 32 ground-cover and 4 grass
  models CC0 [V]; bought packs per §9), instanced, at their own detail levels, placed procedurally. Alternative: a blade's
  shape generated from an art-authored profile (`bevy_grass`'s Bézier blades, MIT; amends V4 row 9 (a) for grass).
- **What ports either way** (`bevy_grass`, MIT, Bevy 0.20): no stored instances (a hash of chunk and index on each piece's
  integer face coordinates), compute culling and append, the detail level per instance by its own dither in a band, the
  density thinned in a FIXED RANK ORDER, a far material carrying the grass colour past the last instance (its share enters
  the ground's far colour), the bend stored per instance (exact motion vectors).
- **Art cards in the deferred path**: alpha-to-coverage needs MSAA, which the reconstruction does not use; the cards use
  HASHED ALPHA TESTING (Wyman & McGuire 2017), which the reconstruction resolves.
- **Density** from S7's cover share and form, client-only, never collides (R12); **wind** from the season's wind (B156).
- **The cost**, priced per Q6 answer at C1 (instanced clumps vs generated blades; shadows 0.4–2.4 ms more in
  `bevy_grass`'s own note; the deferred and motion prepasses counted).

## 8. ROCKS AND TREES

- **Rocks (boulders)** collide: placement by both hosts (hashed Poisson-disk points, B83) accepted against the shipped
  scree and bare-rock shares at the 128 m level (present wherever boulders are drawn; a late tile enters its boulders under
  the 0.5 s ramp); meshes are art (Poly Haven's 37 rock models CC0 [V]), normalised to the law colour, instanced with
  their own detail levels and a dithered hand-over by a fixed rank. Their COLLISION is the game track's (B105 item 4).
- **Trees.** THE TREE RECORD FIRST (V4, owed): the server's skeleton, the art module it selects, the species from S7; the
  set accepted against the 128 m level's cover share (so it never changes as 16 m tiles land); the edits (felled, planted)
  from the second store family (C-4/R-15), folded into the canopy by the same rule on the client (V4 row 7). The drawing:
  near the full asset; middle its own coarser meshes (artist-authored, K13), GPU-instanced from compute placement (not one
  entity a tree — up to hundreds of thousands); far THE CANOPY FOLD as a lit surface — Bruneton & Neyret 2012's far-forest
  shading (Proland's forest plugin, BSD-3 [V]) with ITS TABLES COMPUTED FROM OUR ART'S OWN DETAIL LEVELS (their equality
  holds for their own near representation, which we do not port; no impostor is ported); G-SILHOUETTE (a skyline of crowns
  is a maximum, not a mean; ≤ 1 display pixel). Collision on the game track.
- **Metal's multi-draw indirect is a CPU loop and has no count variant** (VERIFIED, wgpu-hal 30): one instanced draw per
  (species, detail level), the GPU writing each instance count. Bevy's meshlets are not used (experimental,
  MSAA-incompatible, Bevy's own material path).

## 9. ASSETS AND THEIR LICENCES

- **CC0 first**: Poly Haven [V] and ambientCG [V] (counts in the open-source reader's report).
- **Bought**: Fab Standard in any engine [V]; legacy Megascans Unreal-only [V]. Unity Asset Store: usable in other engines
  [V] — but players may not extract the raw files, and in a game where players create content an asset may not be
  monetised without its creator's written permission [V]: shipped assets are PACKED, and a bought asset players build with
  needs its creator's word. The owner's packs checked one by one (this machine holds only "Feel", a C# kit).
- **Textures.com** avoided. **Assets outside git**: a local library folder; the built arrays ship with the client;
  THIRD_PARTY_NOTICES lists every source. **B107 item 4** amended for the ground (Q7).

## 10. THE GATES

- **G-SURFACE-SAME**: `surface_stratum` on the server's CPU, the client's CPU and the client's GPU, byte for byte, the
  golden boxes included (F8's self-check).
- **G-FAR-MEAN** and **G-SHADE-NEST** (§6.4), **the eye's rule** (B27) on every flight leg, **G-SEAM** (blocking, if Q13
  takes the face chart), **G-GRID** (no kind border along a lattice; the province squares measured until the outcrop
  rule), **G-SILHOUETTE** (trees), **G-SURFACE-COST** (the GPU clock, green on wgpu 30 by S0.2; the frame by the frame
  rule).
- **The share maps on three bodies** (L1–L2) and **the textured pairs on three bodies** (M1–M2): the home planet, the
  desert world, a moon (B23 item 3, B36 Q16) — each law's output beside Earth's as a READING.
- **The owner's look** at the four stands framed like the references (the Crimson Desert vista the bar).
- **HR5** on the new Tier-A code, on the owner's word (B74).

## 11. THE ORDER OF WORK

| Step | What | Runs | Its look | ESTIMATE |
|---|---|---|---|---|
| D | Revision 2 → the owner's rulings | documents | — | 1–2 days |
| L1 | The node and point laws on the shard (N1–N6, S1, S2, S4–S7) as SHARE MAPS on three bodies; S2 BENCHED against today's `(S/1.25)²` | bench (no Bevy), beside the move | the maps | 6–9 days |
| L2 | The post-pass (the plane and its coarse copies), the far shares with their closure, both SIZED; the crossings built (the record v10's coder, the new bulk class, the client's reader) | bench + shard + gateway | the maps; the sizes | 5–8 days |
| L3 | The snow law (its own surface law on the chain's fields) and the season record | bench | the snow line by season on three bodies | 3–5 days |
| L4 | The cell pass reads the words (`surface_stratum`, integer, GPU); the volume's top moves once under SURFACE_VERSION | recipe + generator | the census; G-SURFACE-SAME | 3–4 days |
| C14 | The outcrop rule (the rock kind by a lawful smooth field, not the nearest node), with its ask (the ground design's A6) | generator | the cliffs | 3–5 days |
| M1 | AFTER THE MOVE: the bench pass's cost first; the import tool; 4–6 materials; the material map; the textured deferred path (WESL); clip distances; the pair tables and the G-FAR-MEAN harness | window | pairs beside today's, three bodies | 12–20 days |
| M2 | The full set; cliffs; the season layer; the second scale; displacement near the eye (Q12) | window | pairs; a flight | 6–9 days |
| C1 | Grass (per Q6) | window | flight pairs | 6–10 days |
| C2 | Rocks (placement and drawing; collision on the game track) | generator + window | pairs | 4–6 days |
| C3 | The tree record's design; the trees and the canopy fold | design, generator, window | the look | 15–25 days |
| LI | THE LIGHT (B35): far shadows, contact shadows, occlusion — its own design | window | G-LOOK's pairs | — |

L1–L4 and C14 need no Bevy: they run while the move does (B175 item 1). The dry bodies' fine level (Q14) and the next
generator change (the ice's history, sand's law set) are their own steps.

## 12. THE OWNER'S QUESTIONS

**RULED (B176, 2026-11-02): Q2 as recommended ("Earth plants as model"), Q11 as recommended ("Textures before freeze"),
Q13 as recommended ("Chart-free"). RULED (B178, 2026-11-03), one by one: Q1, Q6, Q9, Q10, Q12 as recommended; Q3 yes; Q4 yes on
the bench's size; Q5 yes now; Q7 CC0 where very high quality, bought otherwise (the buy list in B178); Q8 4K as a client
setting; Q14 AMENDED — the fine level on every body, one machinery (the sea gate a defect), not a separate scoped step.**

- **Q1 — Life.** No published law decides it. RECOMMENDED: a charter word (none / microbial crusts / land plants) stated by
  the star system (SL6 row, star system → planet, one word; into B141's digest), set by the published necessary conditions
  and, where they hold, a seed identity choice per body.
- **Q2 — Earth's plants as the stated model** (BIOME1, the tree line, Klein's height, Sankaran, Miami) on every body with
  land plants. This AMENDS B41 and B23 item 3 for plants (they are Earth envelopes, not one constant each). RECOMMENDED: yes,
  stated as the model, with the leaf's hue by the star's spectrum (Kiang et al. 2007, a law).
- **Q3 — SL6: the season record** (§4.3; ~0.78 MB raw a body, the record's coder with it; the gate widened to bodies with
  air and a day). RECOMMENDED: yes.
- **Q4 — SL6: the surface plane** (§4.1; +10–25 % a tile, MEASURED before final; a post-pass, its own version; AMENDS B105
  Q4). RECOMMENDED: yes, after the bench's size.
- **Q5 — SL6: the far shares per 8 km node** (§4.2; ~27 MB raw for the home planet, coded; a new bulk class and arm).
  RECOMMENDED: yes, after the bench's size.
- **Q6 — Grass under V4.** RECOMMENDED: art clumps placed procedurally. Alternative: generated blades from an art profile
  (amends V4 row 9 (a) for grass).
- **Q7 — The textures' source.** RECOMMENDED: CC0 first, bought packs one by one after their licence, shipped packed; B107
  item 4 amended for the ground.
- **Q8 — The texture size.** RECOMMENDED: 2K (256 MiB); 4K only where the pairs show the near rock needs it.
- **Q9 — The laws left out** (§3.5). RECOMMENDED: out until a published law exists; none is replaced by a stand-in.
- **Q10 — The bare-rock law.** RECOMMENDED: the measured exposure (E/P₀) plus the threshold slope REPLACES today's
  `(S/1.25)²` only after its share maps beat it on three bodies (L1).
- **Q11 — The order.** B99 item 3 says the look comes after the base freezes. RECOMMENDED: amend it — the substance laws
  (B99 step 4's own half) and the material drawing go ahead of the freeze, beside the move; grass, rocks and trees after
  the water fill; collision of rocks and trees on the game track.
- **Q12 — The near relief.** RECOMMENDED: displacement within ~50 m, bounded to F2's half metre, instead of parallax.
- **Q13 — The texture chart.** RECOMMENDED: chart-free (no seam by construction; ×2 fetches where projections blend).
  Alternative: the cube face's (u, v) with blended edges and corners and G-SEAM blocking.
- **Q14 — Dry bodies' fine level.** The desert world and the moons have no 128 m or 16 m ground (`fine/read.rs:105-112`),
  so their surface reads the 8 km closure only. RECOMMENDED: arm the fine level on bodies without a sea as its own terrain
  step (its laws on dry ground first), not inside this design.

## 13. THE REVIEWS' FINDINGS AND THEIR ANSWERS

| Finding | Answer | Where |
|---|---|---|
| A-B1 / B-3 snow and season in the static contract | Fixed: the substance is static; snow and wetness are the look's season layer | §3.3, §3.4, §5 |
| A-B2 shard-only inputs, no ask | Fixed: the laws run on the shard, which holds every input; what crosses is asked | §3, §4 |
| A-B3 Q4 rests on a false E, cliffs, HAND; contradicts B105 | Fixed: E ≡ U stated; the plane is a post-pass over stored heights (drainage, threshold links, rivers); amends B105 Q4 explicitly; scree OUT until a cliff law | §2, §3.2, §4.1 |
| A-B4 / B-1f far shares not the near's mean | Fixed: the shard folds the shares (plane coarse copies, far shares); closure where tiles are unsolved, replaced under the ramp | §4.1, §4.2, §6.4 |
| B-1a top-2 truncation | Fixed: the remainder as an untextured term | §6.3 item 5 |
| B-1b, 1c F(b) after the fold; height–colour correlation | Fixed: a coverage-preserving blend (linear in the share) with tabulated visible mean colours | §6.3 item 4 |
| B-1d intermediate mips | Fixed: mip-aware convergence | §6.3 item 6 |
| B-1e luminance weights | Fixed: position-only weights for colour | §6.3 item 7 |
| B-1g no field for the remainder | Fixed: the map's format | §6.2 |
| B-2 bare rock has no local signal | Fixed: measured exposure by E/P₀ + the threshold slope; benched before it replaces today's | §3.2 S2, Q10 |
| B-4 dry bodies lack inputs | Stated: the 8 km closure; the season record's gate widened; the fine level on dry bodies its own step | §4.2, §4.3, Q14 |
| A-I1 records outside the world identity | Fixed: SURFACE_VERSION and the digest; the climate's re-solve a risk to the freeze | §4 |
| A-I2 / B-14 ever glaciated; sand's knob | OUT: the ice's history joins the next generator change; sand seas wait for their law set | §3.5 |
| A-I3 / B-19 the recipe has no ln/exp; the cell pass in vd-recipe | Fixed: the laws on the shard in `Gf`; the cell pass reads words and an integer rule | §3.3, §5 |
| A-I4 rule M at hand-overs | Fixed: the remainder, the four-tap, the fade-band blend, cliffs in a continuous frame, the hex weights, G-SHADE-NEST, the relief bounded | §6 |
| A-I5 / B-6 the chart's seams | The owner's choice with prices; chart-free recommended | §6.3 item 2, Q13 |
| A-I6 Earth envelopes; joins | Q2 asked as an amendment; the joins OUT | §3.5, Q2, Q9 |
| A-I7 / B-13 Q3's size; the fluxes | Fixed: the season record is 0.78 MB raw plus a coder; the snow law on the chain's own fields, its own bench | §3.4, §4.3 |
| A-I8 the life word grows the parent | Asked as an SL6 row, into B141's digest | §4.4, Q1 |
| A-I9 / B-18 province squares | The outcrop rule is a step (C14) before the cliffs; the squares measured until then | §11, §10 |
| A-I10 the look before the freeze; collision | Q11 asks to amend B99 item 3; collision on the game track | §8, §11, Q11 |
| A-I11 trees on data the client lacks; the fold's edits; the silhouette | Fixed: acceptance at the 128 m level; the edits folded; G-SILHOUETTE; no impostor ported | §8 |
| B-5 the lattice split seams; RWS precision; per-piece words | Fixed: integer base ids, local rotation, a slot-indexed buffer | §6.2, §6.3 item 1 |
| B-7 strata at arbitrary tilts | Fixed: the radius as the side projection's axis | §6.3 item 3 |
| B-8 Toksvig from BC5 | Fixed: LEAN baked into the roughness mips | §6.1, §6.3 item 8 |
| B-9 cost | Fixed: 4–8 ms at a walker; clip distances; the bench pass measures | §6.3 items 12, 14 |
| B-10 POM | Displacement recommended (Q12); the mesh-shader line corrected | §6.5 |
| B-11 16 samplers | Fixed: one sampler; `textureLoad` for the map | §6.1 |
| B-12 the map's bits, memory, seasonal rebuild, build cost | Fixed: 32 bits; 480 MiB; the season in the shader; the build on the detail pool, measured at M1 | §6.2, §3.4 |
| B-15 sand under the threshold | OUT until its law set | §3.5 |
| B-16 the soil bound | Fixed: the transient solution | §3.2 S1 |
| B-17 the plane's content and re-solve | Fixed: E dropped (U per node, V2), the area computed by the post-pass, its own version | §4.1 |
| B-20 grass under V4 | Q6's two answers priced separately; hashed alpha | §7 |
| B-21 / A-minor the order and estimates | Fixed: the crossings, C14, the snow law, the coder, the pair tables, the deferred WESL port, the bench pass; M1 12–20 days | §11 |
| B-22 mips, BC7, clipping | Fixed: box mips in linear light, wrap, decoded means, non-clipping remap, `ctt` called directly | §6.1 |
| B-23 the mip bias | Fixed | §6.3 item 13 |
| B-24 laws and units (the example, S_c, Q_bf, Jennings, the star fold, A6, A2↔B1, cost at orbit, soil colours) | Fixed: the example re-worked; tan 35°; Q_bf named and its ratio OUT; daily spreads; one albedo convention; playas on the shard; the order N4 → N2; the laws on the shard (no client cost at orbit); the law tint | §3, §6.1 |
| B-25 / A-minor shares to cells; dual scale; MeshTag; contact shadows on every lit pixel; the probe | Fixed: the hashed dither; the second scale; a slot-indexed buffer and compute-instanced trees; contact shadows' reach is their length; the probe carries the textured shade | §3.3, §6.3, §8 |
| A-minor seed secrecy, ice thickness, Liebig named, assets normalised, three bodies' pairs, the load-time solve's liveness | Fixed | §1, §3.2, §8, §10; the post-pass runs in the solve threads' class (B91, B117) and holds the realm alive like a first solve (SL7) |
