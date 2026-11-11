# Where rock and soil meet, and how a forest looks from above (B226 items 3 and 4, part of item 1): a design study

Read-only study, 2026-11-11. No code was changed, built or run. It covers B226 (3), the grass–rock split drawn as blotches, and
(4), a forest that shows only its floor. It also touches (1), where a whole region is one colour from far away. It was written
against rulings B176–B226, the surface design (`docs/investigation/2026-11-02/surface_design.md`, S1/S2/S4/S7), the point laws'
sources (`docs/investigation/2026-11-05/point_laws_sources.md`) and the renders `grass_30m`, `coast_60m`, `grass_120m`, `wet_2m`,
`forest_30m`, `forest_1km`, `forest_10km` and `grass_10km`.

**How each source was read.** [S] read at source here. [S†] read at source by the cited repo note, not re-read here.
[2] second-hand (a later paper, a table that quotes it, or a search abstract). [M] from memory: to be read before it is built.
EST marks an estimate. Nothing here has been measured.

---

## 0. In one page

1. **(a) The split.** Each 16 m cell gets a SOIL POTENTIAL `s` from the soil production law (Heimsath 1997) set against Roering's
   creep flux, read off the cell's own slope and curvature (Dietrich et al. 1995's DEM method). The cell is bare rock where
   `s ≤ 0`, which happens on sharp crests, on steep convex ground, and wherever the slope is past the soil's critical gradient.
   There is no new law, nothing crosses a realm boundary, and the function is the generator's (`vd-terrain`, `Gf`), so the
   volume can later read the same topsoil.
   - It is computed from the 16 m tiles the client already holds, the way the wet index planes are (`crate::wet`).
   - It is carried at ONE TEXEL PER REFERENCE PIXEL in two new R8 arrays beside the detail map.
   - The shader's `slope_rock + (1 − slope_rock)·exposure` is replaced by that field. The texture heights then choose only
     inside a band one 16 m cell wide around the field's zero line. Everywhere else the share is exactly 0 or 1.
2. **The node's mean exposure is not kept.** That mean is the same production law with one curvature for the whole node, a step
   at `E/P₀`. Its "patchy to 2·P₀" band is contradicted by every dataset read (B191). Where a plane exists, the node's mean
   becomes the fold of the cells' field. The node word survives only where nothing finer is held.
3. **The far rungs (128 m).** The same function on the 128 m heights alone draws nearly all soil, because crests at that scale
   are too blunt to strip. So the far level needs a transfer, measured from the game's own 16 m fold (owner Q3). With it, rock
   lies on ridges and soil in valleys at every rung from about 1 to 900 km, and no region is one colour.
4. **(b) The forest.** The canopy is drawn as a leaf layer by the turbid-medium law.
   - Its colour is the two-stream reflectance of the leaves (Sellers 1985). That is about 2–3 times darker than one leaf, the
     colour the game draws today.
   - How much floor shows is the gap law along the eye's own ray: `(1 − f)^(Δz/((H − H_b)·μ))`. Here `f` is the plants' green
     share the game already computes (Cai's Beer constant is 0.5, the spherical-leaf value), and `H` is Klein 2015's height.
   - There is no distance switch and no rung switch. Under the crowns the floor shows, lit through the canopy; from above, the
     forest is dark green.
5. **(c) Additions.** The plants' water per cell from the routing the wet law already has (green hollows and river lines in dry
   land), each slope's own sunlight, the land's BRDF from MODIS's kernels, and leafless deciduous seasons. All of these run on
   data the client already holds.

## 1. The causes (code-verified)

**C1. The pixel's rock is a mean share, so the textures turn it into a spatial pattern.** In `ladder_fade.wesl:2088-2098` the
rock share is `slope_rock + (1 − slope_rock)·exposure` (the relief reads the same at `:1004-1006`). `kinds_blend` (`:1956`) then
shows the rock wherever a texture quantile passes `1 − rock` (`share_pick`/`max_pick`, `:1881-1903`, B218). Any share strictly
between 0 and 1 is therefore drawn as blotches at the scans' own scale, spread evenly over the whole area it covers.

There are two such shares:

| Share | Where it comes from | What it does |
|---|---|---|
| `exposure` | The 8 km node's bare-rock word, `vd_terrain::substance::node` (`substance.rs:537-617`): whole province rock at `E/P₀ ≥ PATCHY_END = 2` (`:60`), weathered face at 1–2, else soil. It is blended between node centres (`client/src/substance.rs:618-636`) | Every place between a rock node and a soil node reads, for example, 0.5 rock everywhere: the camouflage in `grass_30m`, `coast_60m` and `wet_2m` |
| `slope_rock` | `min(tan²θ/1.25², 1)` (`:1257-1260`, `vd_terrain::surface::rock_share`) | Roering's flux DENOMINATOR `1 − (S/S_c)²` read as a coverage. It is not a share in Roering 1999. It gives 31 % rock at 35°, as blotches on every slope |

**C2. Two choices made in code were contradicted by the sources.**
- B191 found the node bands contradicted by every dataset: soil survives on 30–50 % of hillslopes at E ≈ 13 × P₀ (Neely 2019
  [S†]), and on more than 80 % at 5 × SPR in Heimsath 2012's model [S†].
- B97 moved the 16 m solve to tan 35°, yet the shader still reads 1.25.

**C3. The forest's colour is one leaf's.** `PLANT_LAW_COLOUR[Broadleaf] = (0.073, 0.094, 0.051)` (`client/src/substance.rs:79-87`)
is a single fresh leaf's splib07a reflectance, drawn on the cover's ground scans. No canopy optics exist: a closed canopy absorbs
by multiple scattering and self-shadowing, and its visible albedo is about 0.03–0.05 (§4). From 1–10 km the forest therefore
reads as an olive floor (`forest_1km`, `forest_30m`).

**C4. Far away, the colour is the node's.** Past the textures' mips the pixel is the share-weighted law colour, and its rock share
is the node's word. That gives one colour per 8 km node, and per plate where one province's rock covers it (B225).

## 2. The laws and their sources

| Law | Form | Constants (calibration body) | Mark |
|---|---|---|---|
| Soil production | `P = P₀·e^(−h/h₀)` | Tennessee Valley CA: P₀ 77 m/Myr, h₀ 0.43 m (game `P0_M_YR`, `H0_M`); Oregon Coast Range: P₀ 268 m/Myr (Heimsath et al. 2001, ESPL 26), h₀ ≈ 0.37 m (2.68 m⁻¹) | TV [2] (the game's [B], and Yoo et al. 2005's table); OCR P₀ [2] abstract, h₀ [2] AGU abstract |
| Soil mass balance | `∂h/∂t = (ρr/ρs)·P(h) − ∇·q` | ρr/ρs = 2 (Roering et al. 2007; DiBiase 2023's table) | [S†] |
| Creep flux (nonlinear) | `q = κ·S/(1 − (S/S_c)²)` | κ 0.003 m²/yr, S_c 1.25, Oregon (Roering, Kirchner & Dietrich 1999, WRR 35); the game names both (`refine.rs:58-75`, `surface.rs`) | [M] values; the paper [2] |
| Linear creep, Tennessee Valley | `q = −κ∇z` | κ ≈ 50 cm²/yr (Heimsath 1997, via Yoo et al. 2005's table) | [2] |
| Soil depth from DEM curvature | steady `h = h₀·ln((ρr/ρs)·P₀/∇·q)`, with deep colluvium where `∇·q ≤ 0` | Dietrich et al. 1995 (Hydrol. Proc. 9, 383–400); Heimsath 1997 (curvature inverse to depth) | [M] / [2] |
| Bare share against mean slope | `f_rock = (S̄ − 35°)/(S_c,rock − 35°)` (DiBiase 2023 Eq. 4) | S_c,rock 49° (fractured) to 57° (massive) (Neely 2019); at the 15 m slope scale soil averages 37–39° and rock 45–48° | [S†], used as a CHECK |
| REI data | 20 San Gabriel catchments, E against S̄ against REI (DiBiase 2012, Table 3.2) | Earth reading | [S†], a check |
| Canopy two-stream | Sellers 1985 (IJRS 6, 1335); CLM5 §2.3: `G(μ) = φ₁ + φ₂μ`, `ω = α + τ` | CLM5 Table 2.3.1, VIS leaf α/τ: broadleaf deciduous 0.08/0.06, needleleaf 0.09/0.04, C3 grass 0.05/0.05 | [S] (CLM5 tech note, read here); Sellers [2] |
| Gap probability | `P_gap = exp(−G·Ω·LAI/μ)` (Nilson 1971; Monsi & Saeki 1953) | G = 0.5 spherical (Ross 1981) = Cai's `CAI_K` 0.5 in code; clumping Ω (Chen et al. 2005) | [M]; the code [S] |
| Canopy height | `H = 19.3 + 0.077·(P − PET)` (Klein, Randin & Körner 2015) | Its unit is open (point_laws §8) | [S†] |
| Leaf ρ and τ spectra | LOPEX93 (Hosgood et al. 1994), or PROSPECT-D (Féret et al. 2017) | Earth's leaves | [M] |

## 3. (a) The split by the ground's own soil law

### 3.1 The function: one per 16 m cell, on both hosts

`vd_terrain::substance::soil_plane(heights, words) -> (s, h)` works in `Gf` on a tile's finished heights (`l2.rs`: 640 × 640
quarter metres, the tile and half its buffer, so the one-cell halo is inside the raster).

- **Slope and convexity.** From the cell's 3×3 window (the Evans/Zevenbergen–Thorne quadratic): the slope `S`, the profile
  curvature `k_p` and the contour curvature `k_c`.
- **Soil flux divergence.** The 2-D divergence of the nonlinear flux, taken analytically (no face-difference noise):
  `D = κ·[ g_p(r)·k_p + g_c(r)·k_c ]`, with `r = S/S_c`, `g_c = 1/(1 − r²)` and `g_p = (1 + r²)/(1 − r²)²`.
  At `r → 0` this is linear creep, `D = −κ∇²z`.
- **Potential.** `s = ln((ρr/ρs)·P₀ / D)` where `D > 0`. Where `D ≤ 0` (a hollow), `s = +∞` and the soil accumulates.
  Where `S ≥ S_c`, `s = −∞`: no steady soil exists there, which covers the rock law's crags past 51° (B211–B212).
- **Depth.** `h = h₀·max(s, 0)`. Bare rock wherever `s ≤ 0`.

The node's rate does not enter directly, and that is lawful. In a steady landscape the shape carries the rate: faster ground is
steeper and sharper, which raises `D`. Roering 2007's `E = (ρs/ρr)·κ·C_HT` (rate equals creep times hilltop curvature) is read on
the bench as a CHECK of the named κ against the 16 m solve's own node rate (`l2.rs` step 1), never as a fit.

**What it gives on the 16 m ground** (ARITH, EST). The creep-free solve (B97) leaves V crests one cell wide, where
`C ≈ 2S/16 m`. A crest is bare once its sides pass:

| Constant set | A crest is bare once its sides pass |
|---|---|
| Tennessee Valley (P₀ 77, κ 50 cm²/yr) | ~14° |
| Oregon (P₀ 268, κ 0.003, S_c 1.25) | ~33° |

Round hilltops of 300 m radius (`C ≈ 0.007`) keep 0.5–1.2 m of soil. Planar slopes keep their soil until the soil's critical
gradient, and the crags are bare. The constant set is owner question Q1. The heights' 0.25 m step gives a curvature noise of
`σ_C ≈ 0.0013 m⁻¹`, which is 1–7 % of the critical curvature except on near-critical planar slopes (risk R3).

### 3.2 Where it runs and what crosses: nothing

- **The client.** A plane per held 16 m tile, made when the tile lands, kept like the wet index planes (`wet.rs`,
  `KEPT_PLANES` 96). Each plane is one byte per cell, the cell's rock share as defined in §3.3, plus a mean pyramid.
- **The server.** Later, the same `s, h` give the volume its topsoil (surface design §3.3, B99 step 4). That is why the function
  lives in the generator (SL10) and not in `vd-client`.
- **SL6.** No ask: both hosts hold the tile's bytes. B178 Q4's approved surface plane is not needed for this.

### 3.3 The carriage: a field at the reference pixel

The material words (18² texels per slot, `MATERIAL_STEP` 3.875 columns) are 62 m wide at rung 4 and 124 m at rung 5. That is too
coarse to draw a 16 m pattern where it is still visible at 1–30 km.

The detail map's fine level is already one texel per reference pixel at every rung: the finer rung's columns, two to a cell
(`client/src/detail.rs`, `FINE_TEXELS` 128, `OWN_TEXELS` 64). Its RGBA is full (the normal, and the river's share). So: **two new R8
arrays, `detail_rock_fine` and `detail_rock_own`**, with the same slots, the same filter, and the same fade blend as the normals.
The shade then hands over with the shape and no rung moves it (W16).

Each texel holds `ρ`, the rock share of its footprint:
- **Texel finer than a 16 m cell (rungs ≤ 5).** `ρ = clamp(½ − s̃/(2b), 0, 1)`. Here `s̃` is `s` bilinear between the cell
  centres, and the BAND `b = |∇s̃|·w/2` with `w` one 16 m cell, the field's own resolution (Q2). Outside the band `ρ` is
  exactly 0 or 1.
- **Coarser texels.** The mean of that same ramp over the footprint. It is read from the plane's pyramid, whose cells hold the
  ramp's mean from 4×4 sub-samples, so near texels and far texels agree exactly.

### 3.4 The shader

- `rock = ρ` (fine and own blended by `w`, as the normal is) replaces `slope_rock + (1 − slope_rock)·exposure`, in `detail_shade`
  and in the relief's shared block (`:1004`, word for word in `ladder_fade_prepass.wesl`).
- `kinds_blend` is unchanged. `share_pick` returns its share untouched at 0 and 1 (`band = 0`), so the textures choose ONLY in
  the band. The coverage-kept blend (B218) keeps the mean there.
- Pixels that are wholly soil or wholly rock stop reading the other class's layers (`rock < SHARE_FLOOR`). Today every pixel at
  `exposure` 0.3–0.6 reads both, so this is likely a saving on the ground pass (to be measured).
- `exposure` (`material_a.a`) stays the closure word for slots with no plane (§3.6).

### 3.5 What else changes with it

1. **The node law always names its soil.** `node()` returns the soil kind by the weathering degree (N3) even when the node's
   word says rock. A soil cell on a fast-eroding belt must have one.
2. **The plants.** Liebig's minimum moves to the pixel: the plants take `f·(1 − ρ)`, where `f` is Cai's green share with no
   node soil cap. On whole cells `min(f, soil) = f·soil` (`substance.rs:905-917`).
3. **The snow's holding share and the wet share carry the same defect.** The snow's `(1 − slope_rock)·word` and the material
   texel's wet share are both drawn as textured shares, so both blotch. Their cure is the same carriage. It is registered here
   and is not part of this step.
4. **The wet law's soil depth.** It could read the cell's `h` instead of the node's. That waits for the bench, because hollows'
   `h` has no steady value (R6).

### 3.6 The far rungs, and the node's mean

**The law's own answer at the node.** The node law is this same law with one curvature everywhere, `D = (ρr/ρs)·E`, which gives
all bare or all soil at `E = P₀`. The cells' field spreads that step into a share, which is what the data show (the soil
"patchy" across a range of E). So the node's mean is NOT kept. Where planes exist, the node word becomes their fold. It stays
only where nothing finer is held, as the last closure, still marked contradicted.

**At the 128 m level** (L1 serves rungs 7–12, the far copies of B217):
- The same function on the 128 m heights alone is blunt: a crest cell's `C ≈ 2S/128 m` stays under the critical curvature, so
  it draws soil nearly everywhere.
- The 16 m fold is held only within the 16 m reach. Past it a transfer is needed: `ρ₁₂₈ = T(s₁₂₈, S₁₂₈)`, measured on the bench
  from the game's own 16 m fold on the eight stands and three bodies. It uses no Earth number. It is the same kind of closure as
  §4.2's "calibrated so the fold equals the fine tiles'", ruled under B178 Q5.
- Placed by the 128 m potential's own rank, it puts rock on 128 m ridges and steep faces and soil in valleys at 1–900 km.
- **The rows (rung ≥ 13):** each node's fold of the held 128 m planes. Past those, the node word.

**The seam.** The hand-over from the 16 m field to the 128 m transfer sits at the rung 6/7 fade, about 20–45 km out (EST). It
must pass W16's gate: no mean step over one display level. `grass_10km` already shows the 16 m reach's square edge in the
SHADE, a defect of the same reach, registered.

## 4. (b) The canopy from above, by law

**The medium.** Where the life form is a tree form (`Broadleaf`, `Conifer`), the crowns are a turbid leaf layer from the crown
base `H_b` to the top `H` over each point:
- `H` is Klein 2015's height, from the node's P − PET.
- `H_b` is owner question Q5.
- The layer's vertical optical depth is `τ_c = −ln(1 − f)`. Here `f` is Cai's green share, the fAPAR-max that Cai et al. fit
  with Beer's `k = 0.5`, which is `G = 0.5`, spherical leaves. So `f` is the share of the ground the crowns hide straight down.
- The per-pixel `f·(1 − ρ)` (§3.5) gives forests gaps on rocky ridges for free.

**The hand-over is the ray's own path, with no distance and no footprint in it.** For a pixel at `p`:
- `Δh = (eye − p)·n̂`, the eye's height over `p`'s ground plane, with `n̂` the detail map's normal.
- `μ = Δh / |eye − p|`.
- `Δz = min(Δh, H) − min(Δh, H_b)`.
- The floor shows on `P_v = (1 − f)^(Δz/((H − H_b)·μ))`, and on all of it when `Δh ≤ H_b`.

Walking under the crowns, the floor shows, as today. From above the canopy, `P_v = (1 − f)^(1/μ)`: 16 % of the floor shows at
nadir for `f = 0.84`, and none at grazing views. The result is continuous in the eye's position at every height, so no seam is
possible.

**The floor's light.** The floor seen through gaps or walked on is lit through the crowns: direct light by the same law toward the
star, `(1 − f)^(1/μ_s)`, and diffuse by the two-stream's diffuse transmittance. These enter B187's existing `lit` and `occlusion`
channels. A forest's floor is dark, as it should be.

**The crowns' colour.** Sellers' two-stream reflectance of the layer (`τ_c`, `ω = α + τ`, `G` by χ_L) over a black floor, since the
floor's share is carried by `P_v`. For a semi-infinite layer the isotropic form is `R∞ = (1 − √(1−ω))/(1 + √(1−ω))`. On CLM5's VIS
leaves (ARITH):

| Life form | ω | R∞ |
|---|---|---|
| Broadleaf | 0.14 | 0.038 |
| Needleleaf | 0.13 | 0.035 |
| Dense grass | 0.10 | 0.026 |

That is 2–3 times under one leaf's 0.07–0.09, in line with forests' measured visible albedos of about 0.03–0.05 [M]. The game
needs RGB rather than VIS: ρ and τ spectra (LOPEX93, or PROSPECT-D) folded as the law colours are, with CLM5's broadband values
as the check (Q6). The view-dependent hot spot (4SAIL, Verhoef et al. 2007) is a later refinement.

**Data.** A fifth material array, RGBA8 at 18² (f, H, H_b, the form's ω index), 1.3 KB a slot. All of it comes from the climate
record and rows the client already holds. Nothing crosses.

**Trees later.** When the tree assets arrive near the eye, they take the medium's own `f` and `H` (the same law instanced), and
the medium fades by the share the drawn trees occupy.

**From 100 m to 5 km the crowns span pixels,** so a flat green layer reads as carpet. A crown-texture scan for the canopy's layer,
normalised to its law colour like every ground scan, is the art question Q7.

## 5. (c) What the far view lacks, by published laws, on data the client already holds

1. **The plants' water per cell.** Cai's water limit reads the cell's supply: rain plus the run-on that B221's steady-state
   routing already computes (`a·q` per contour, O'Loughlin 1986). This gives green hollows and river lines in dry land, and
   pale spurs. Ecohydrology finds greenness rising with the topographic wetness index in water-limited catchments (Hwang et al.
   2012 WRR [M]). Check against Landsat/MODIS NDVI against TWI [M].
2. **Each slope's own light.** The cell's seasonal direct beam on its plane, from the almanac's sun path (closed form, Swift 1976
   [M]), enters Cai's light limit and Priestley–Taylor's PET. Poleward slopes come out greener in dry lands and hold snow longer.
3. **The land's BRDF.** The ground is Lambert today. The Ross-Thick/Li-Sparse kernels with MODIS MCD43 weights per cover class
   (Lucht, Schaaf & Strahler 2000; Schaaf et al. 2002 [M]) add the hot spot and the darker forward view, the strongest optical
   cue from aircraft and orbit. Cost: about 10 ALU per pixel.
4. **Leafless seasons.** Deciduous canopies outside their growing season (N1, TREELIM) drop `f` toward their stems, so the floor
   and snow show from orbit. CLM5's ground under canopy `α_g = α_soil(1 − f_sno) + α_sno·f_sno` holds the forest–snow contrast
   [S]. MODIS MCD12Q2 phenology is the check [M].

## 6. Prices (EST unless marked)

| Item | Cost |
|---|---|
| Soil plane per 16 m tile (640², Gf, one ln a cell, 4×4 ramp sub-samples) | ~0.1–0.3 s on one core, the order of the wet plane; 262 KB + 87 KB pyramid; 96 kept ≈ 34 MB RAM |
| The same per 128 m far tile | ~0.1–0.3 s each; the disc from orbit holds 10²–10³, on the builders' idle time (B127's rule) |
| R8 rock arrays (fine 128² + own 64²) | 20 KB a slot, 6 144 slots: **+123 MB on the card** (atlas 480 → 603 MB); +25 % bytes per map upload |
| Shader (a) | +2 samples; −1 to 2 layer reads on whole-class pixels (likely a net saving; measure on the ground pass) |
| Canopy words (fifth RGBA8 at 18²) | 1.3 KB a slot, 8 MB; shader ~25 ALU and 2 `pow` per tree pixel |
| (c) 1–2 | Reuse the wet planes' routing; a per-cell insolation, small |
| (c) 3 | About 10 ALU per pixel |
| Bytes across a realm boundary | **None** (SL6 untouched); the world's shape untouched; no generator or fine version |

## 7. Risks

- **R1. Crests are the grid's.** The 16 m solve has no creep (B97), so its crests are one cell wide. The bare crest line's width
  and how often it appears are set by the grid as much as by the law. Check: the function on Earth's lidar resampled to 16 m (§8).
- **R2. The constant set moves the look a lot.** Bare crests start at ~14° sides on Tennessee Valley's set and ~33° on Oregon's.
  Changing P₀ also moves S1's depths, and with them B221's wet pictures.
- **R3. Near-critical planar slopes.** `g_p` amplifies the 0.25 m curvature noise, so speckle is possible at r ≈ 0.8 (45°).
- **R4. The far transfer.** It is a measured function of the game's own law, not a published one. If it misses the fold, the
  rung 6/7 hand-over shows a mean step (W16). The fallback is Q3 (b).
- **R5. Card memory.** +123 MB; or fewer pages, which means more pieces drawn without a map.
- **R6. Hollows.** Their soil depth has no steady value (Dietrich 1995's infill, emptied by landslides). The split does not need
  it; the cover and the wet law do.
- **R7. The node word as last closure.** It stays contradicted where no tile is held. Dry and airless bodies need their own
  regolith and slope law (N6); this function runs only where soil is produced.
- **R8. Canopy.** `H_b` needs a source. The colour needs ρ/τ spectra. Without crown texture it reads as carpet at 0.1–5 km.

## 8. Bench and renders before any build

1. **The function on Earth's lidar at 16 m** (the measuring stick, B79 Q1): the San Gabriel catchments against DiBiase 2012's REI
   and Neely 2019's mapped rock and `f_rock(S̄)`; the Oregon Coast Range against its soil-mantled hills. Run both constant sets.
2. **Maps on the eight stands and three bodies:**
   - `s` and the bare share;
   - the share against the 100 m mean angle (DiBiase Eq. 4 as a reading);
   - κ implied by `E = (ρs/ρr)·κ·C_HT` against the named κ;
   - the transfer's fit and the step at the 16 m reach.
3. **Renders at B226's stands and heights, before and after:** `grass_30m`, `coast_60m`, `grass_120m`, `wet_2m`, forest at
   30 m, 1 km and 10 km, plus 50 and 300 km. Also the ground pass's price at the walker and at 600 m.

## 9. Questions for the owner (each with a recommendation)

- **Q1. Which calibration body sets the soil's four constants?**
  - (a) Oregon Coast Range for all four: Roering 1999's κ and S_c, Heimsath 2001's P₀ 268 m/Myr and h₀ ≈ 0.37 m.
  - (b) Tennessee Valley for all four: P₀ 77, h₀ 0.43, κ ≈ 50 cm²/yr.
  - (c) Today's mix.
  - **Recommend (a).** It is one body. Heimsath 2012 shows P₀ rising with E, so 77 sits at the low end. Hills keep their soil and
    only steep, sharp ridges go bare (R2).
- **Q2. How wide is the band in which the textures choose?**
  - **Recommend one 16 m cell,** the field's own resolution. Half a cell would draw edges sharper than the field knows.
- **Q3. Who decides the far amount?**
  - (a) The finest law decides, and coarser levels predict it by a transfer measured from the game's own fold, with the seam
    measured.
  - (b) The coarser level decides the amount and the finer only places it. That is W16 by construction, but the amount then
    comes from the transfer everywhere.
  - **Recommend (a), measured first; (b) if the step at the 16 m reach passes one display level.**
- **Q4. What happens to the node law's `E/P₀` bands?**
  - **Recommend retiring them from the drawing wherever a plane exists,** keeping them only as the last closure. The node law
    then always names its soil kind (§3.5.1).
- **Q5. Where is the crown base?**
  - (a) A published leaf-area profile by life form (Lalić & Mihailović 2004 [M], to be read first).
  - (b) Leaves over the whole height. That draws a green haze at eye level until the trees arrive.
  - **Recommend (a).**
- **Q6. Which spectra set the canopy's colour?**
  - **Recommend Sellers' two-stream on LOPEX93's measured ρ and τ,** folded like the law colours, with CLM5's VIS values as the
    check.
- **Q7. What texture do the crowns get from above?**
  - **Recommend a CC0 or bought aerial canopy scan as the canopy's layer at its law colour now** (B226 (4) asks for a forest
    seen as a forest), replaced by the trees' far forms when that step comes.
- **Q8. Which of §5 comes forward?**
  - **Recommend (c) 1, the plants' water per cell, and (c) 3, the BRDF, with this step.** Both use data already held.
  - (c) 2 and (c) 4 with the season work.

Sources read here: CLM5 tech note §2.3 (escomp.github.io/CTSM). Search abstracts: Heimsath et al. 2001 ESPL 26; Yoo et al.
2005's parameter table; Sellers 1985; Roering et al. 1999 WRR 35.
