# The ecotone: published laws that make a boundary between plant kinds gradual (B233): a sources study

Read-only study, 2026-11-11. No code was changed, built or run. It answers the floor bench's B233 finding (the status file, the
night entry): the floor's kinds JUMP where BIOME1's class changes (litter 1 → 0 at the forest's edge, living cover 0.4 → 0 from
grass to scrub), ragged along the climate's contours but SPECKLED node to node in the mountains. Read against rulings B176 Q2,
B220–B240, `crates/terrain/src/substance.rs` (`PLANT_TYPES`, `plant_climate`, `kept_types`, `CoverClimate`, `bucket_year`),
`crates/terrain/src/substance/floor.rs`, `crates/terrain/src/soil.rs`, `crates/terrain/src/climate.rs` and
`docs/investigation/2026-11-05/point_laws_sources.md` §6–§7.

**Marks.** [S] read at source here (full text, the code, a model's own documentation). [2] second-hand (an abstract, a later
paper, a summary). [M] from memory, to be read before anything is built. ARITH a sum done here. EST an estimate.

---

## 0. In one page

1. **The step is BIOME1's, not the floor's.** Every floor law is continuous in its inputs (Cai's green share, the AET, the
   light); only the gate `form` is discrete. BIOME1 (Prentice et al. 1992) is a presence/absence rule on hard limits, and its
   dominance step (the lowest class kept) turns one passing limit into a whole new floor [S code, `kept_types`].
2. **The speckle in the mountains is the node, not the law.** Each node's class is read at ONE air height (its row's annual
   mean, a whole-kelvin byte, `temperature_k(row)`) plus its 2° cell's anomaly; every cell under it reads that class (the client
   draws the cover per node, `crates/client/src/substance.rs:973`) [S code].
   Neighbouring mountain nodes stand hundreds of metres apart, so they fall on alternate sides of a limit. One kelvin of the byte
   is 154 m of height at Earth's 6.5 K/km (ARITH): a contour drawn from the bytes would also step at node edges.
3. **The annual mean CLOSES at any point already.** The row's temperature is the closed form `T = t_mean + t2·P2(sin φ) −
   Γ·(z − datum)` (`climate.rs:411`, written to the row at `artifact.rs:1992`) [S code]. Both hosts can evaluate it at each
   16 m cell's own height with no byte and no new data: the class then follows the slope's own contour, not the node.
4. **Published DGVMs keep the limits HARD.** LPJ-GUESS applies the bioclimatic limits to the mean climate of the last 30 years
   [S]; its gradual edges come from COVER (establishment only on the ground trees leave, productivity), not from soft limits.
   No published law turns BIOME1's limits into a share of ground.
5. **What makes real ecotones gradual** is (a) the place's own sub-grid climate (height, aspect, soil water) — closes; (b) the
   climate's year-to-year spread against a limit (Neilson; Allen & Breshears' 2 km shift in under five years) — the variance is
   NOT a held field; (c) dispersal and patch dynamics — a named kernel. Earth's fitted ecotones (Sankaran 2005, Hirota 2011,
   Hogg 1994–97) are READINGS of the width to check a bench against (B38), not laws for another body.
6. **The floor takes a share with no new law**: the floor is linear in its kinds, so `Floor = Σ_k s_k·floor(form_k, kept_k, …)`
   with `s_k` the share of the cell in each BIOME1 outcome; the coarser rung's share is the mean of the finer (B227) exactly.
7. **Recommended order:** per-cell climate (closes, no data) → α by BIOME1's own definition from B221's bucket at the cell's soil
   depth (closes) → a width rule (the owner's choice, §8 Q3) → aspect (a law change, priced) → renders at every height (B233).

---

## 1. Limits into probabilities: the year-to-year spread

**What is published.**
- **LPJ-GUESS's documentation** (Smith et al.; `guess.pdf`, §4.6.1) [S]: "bioclimatic limits determine which PFTs are able to
  establish … The limits are applied to the average climate of the last 30 simulation years, to account for factors such as
  landscape heterogeneity and migration lags"; and "all individuals of a PFT are killed if coldest-month temperatures, averaged
  over the last 30 years, fall below a minimum threshold for survival". The hard limit on a long mean is the published practice.
- **Sitch et al. 2003 (LPJ-DGVM)** [M]: the same limits on 20-year running means (Tc,min survival; Tc,max, GDD5,min
  establishment). Its table must be read before quoting it.
- **Neilson 1986** (Science 232, 27–34) [2]: biome boundaries in the North American Southwest read as the FREQUENCY of weather
  regimes favouring C4 grasses against C3 shrubs, from long monthly records. **Neilson 1993** (Ecol. Appl. 3, 385–395) [2]:
  ecotones shift through drought, insects and fire; patches small at an ecotone, larger away from it.
- **Allen & Breshears 1998** (PNAS 95, 14839) [2]: a ponderosa-pine forest / piñon–juniper ecotone moved 2 km or more in under
  five years in the 1950s drought, and held for 40 years: the edge is set by the extreme year, not the mean.
- **Camarero & Gutiérrez 2004** (Climatic Change 63, 181) [2]: Pyrenean treeline advance fell as March temperature's
  interannual variability rose.
- **Hogg 1997** (Agric. For. Meteorol., DOI 10.1016/S0168-1923(96)02380-5) [2]: the boreal forest–grassland boundary is set by
  CHRONIC (long-term) moisture deficit — evidence for the mean, against the share of years, on that boundary.
- **Conrad 1941** (Mon. Weather Rev. 69) [2]: the relative variability of annual rain follows one curve against the mean annual
  rain over ~360 stations — the only candidate found for a body-free spread of the water variable (a NAMED Earth calibration).

**The form.** With a variable `x` (Tc, GDD5, α …) spread `σ` about its mean `x̄`, the share of years a lower limit holds is
`Φ((x̄ − x_lim)/σ)`. The 10–90 % band is `2.56·σ/|∇x̄|` wide in space (ARITH). In height, at Γ: σ 0.5 K → ~200 m, 1 K →
~390 m (ARITH, illustration); on a plain the same σ spreads over hundreds of kilometres, since a latitudinal gradient is ~10³
times weaker per metre than the lapse rate (EST). Earth's treeline ecotone spans "tens to hundreds of metres" [2] — consistent.

**Closure.** The climate record holds 16 seasons of ONE mean year: no interannual variance anywhere. A temperature spread has no
law on held fields (Hasselmann 1976's stochastic climate model [M] would need the weather's forcing noise, which the game does not
hold; B148 measured the home planet's storms calm). **The share of years is not a share of ground**: no source found maps one to
the other — a tree that lived through 60 % of years is either standing or dead. Adopting it is a STATED CHOICE.

## 2. Continuous plant-type shares (dynamic vegetation models)

- **LPJ-GUESS, the area-based mode** (Smith et al. 2001, appendix) [S]: "the overall establishment rate for trees is proportional
  to the fractional ground area not covered by trees. As tree cover approaches 100 %, establishment is reduced by the degree of
  shading … estimated by the Lambert–Beer law" (applied past FPC_tree 0.9); saplings only on the ground woody plants leave.
- **LPJ-DGVM** (Sitch et al. 2003) [M]: each PFT's foliar projective cover `FPC = CA·P·(1 − e^(−0.5·LAI))`; the grasses take
  what the trees leave; trees capped near 0.95. The PRESENCE gate stays BIOME1-like; the COVER ramps by productivity, so a
  water-limited edge thins, but a temperature limit (Tc) is still a step.
- **BIOME3** (Haxeltine & Prentice 1996) [M]: each PFT's NPP-optimal LAI and the tree–grass competition by NPP — continuous LAI,
  discrete winner.
- **The game already holds the continuous half**: Cai et al. 2025's green share `f` (`fapar_max`) is a smooth function of the
  season's air, deficit, light and rain [S code]. The floor's litter index `Λ = LAI·τ/k` reads it smoothly; the 1 → 0 jump is the
  class's gate alone (`floor()` sends Grass/Scrub/Desert to other branches) [S code].
- **Closure**: establishment/mortality dynamics are TIME-STEPPED state (T3: the land's shape never steps; live state crosses as a
  diff) — a DGVM's cover is a history, not a function of `(seed, address, charter)`. Only its steady-state readings could serve.

## 3. The treeline and the alpine ecotone

- **Körner & Paulsen 2004** (J. Biogeogr. 31, 713–732) [2]: climatic treelines at a root-zone growing-season mean of 6.7 ± 0.8 °C
  over 46 sites, 68° N–42° S; temperate and Mediterranean 7–8 °C, equatorial 5–6 °C; season length and thermal sums "no
  predictive value" globally. Later revised to 6.4 ± 0.7 °C [2].
- **Paulsen & Körner 2014, TREELIM** (Alpine Botany 124, 1–12) [2, GMBA's page]: the season = days with mean > 0.9 °C, ≥ 94
  days, mean ≥ 6.4 °C; 376 treelines from satellite images; a snow and a water sub-model limit the season. Built today at the
  NODE (`TREELINE_*`, `plant_climate().trees`) [S code].
- **The ecotone's parts** [2]: the timberline (closed forest's upper edge) → the treeline (the uppermost groups of upright
  trees) → the tree species line (krummholz, crippled trees). Its width: "tens to hundreds of metres", "usually not more than a
  few hundred metres and often much narrower" (Holtmeier's reviews, via search) [2].
- **Harsch & Bader 2011** (Glob. Ecol. Biogeogr. 20, 582–596) [2]: four forms — DIFFUSE (growth limited by the season's warmth,
  the only form in equilibrium with temperature), ABRUPT and ISLAND (establishment limits), KRUMMHOLZ (wind, snow and ice
  dieback). **Bader et al. 2021** (Ecography 44, 265–292) [2]: describe an ecotone by tree DENSITY (cover, clustering) and
  STATURE (height, shape).
- **Aspect**: the treeline's height against slope exposure differs by region (Rita et al. 2023, Ecol. Evol.: higher on
  equator-facing slopes in the Southern Alps, the reverse in the land-use-shaped Apennines) [2]. Körner's root-zone isotherm is
  measured in the canopy's shade, which damps the aspect term [2].
- **Closure**: TREELIM per 16 m cell closes with §0 item 3 (the season's air at the cell's own height). The DIFFUSE form's thinning
  is Cai's green share falling with the season's warmth (already continuous); the krummholz band has NO closed share law (wind
  abrasion over the snow, no held snow-depth field) — registered, its look is the trees' assets (B227).

## 4. The forest–grassland boundary by water

- **Walter's two-layer hypothesis** (Walter 1939, 1971; reviewed by **Ward, Wiegand & Getzin 2013**, Oecologia 172, 617–630)
  [2]: trees reach deeper water, grasses the topsoil's; Walter meant it for dry, level, sandy savannas of 100–600 mm; to ~250 mm
  grasses dominate nearly alone, to ~500 mm they are functionally dominant; "within the scope of Walter's original intentions
  this hypothesis works remarkably well". **MAPSS** (Neilson 1995) [M] implements it as a two-layer water balance for tree and
  grass LAI.
- **Sankaran et al. 2005** (Nature 438, 846–849; 854 African sites) [2, the supplement read in part]: the MAXIMUM woody cover rises
  linearly with MAP below 650 ± 134 mm (the 0.99 quantile, a bent-cable piecewise fit; a breakpoint near 625 mm in the supplement
  [2]); above it rain allows canopy closure and fire/herbivory decide. The slope and intercept (0.14 %/mm, ~100 mm at zero) [M].
- **Hirota et al. 2011** (Science 334, 232–235) [S, text extracted]: three states by tree cover — forest ≥ 60 %, savanna 5–60 %,
  treeless < 5 %, 1 km² MODIS cells in Africa, Australia and South America; "Our logistic regression models predict that
  fraction [of sites in each state] as a function of rainfall" (the fits in table S3, not read). **Staver, Archibald & Levin
  2011** (Science 334, 230–232) [2]: cover bimodal at 1 000–2 500 mm with < 7 dry months; there only fire separates the states.
- **Hogg 1994/1995** (Can. J. For. Res. 24, 1835–1845) [2]: the boreal forest where `P − PET > 0`, the aspen parkland from 0 to
  −15 cm a year, the grassland below; moisture tracked the boundary better than any temperature variable.
- **Closure**: MAP, the season's rain shares and PET are held per node; Sankaran's bound and Hogg's band CLOSE as functions, but
  each is an Earth FIT on one region's PET law and one disturbance regime (fire, grazing — the game holds neither). The water
  side that stays inside BIOME1's own law is α itself (§5 b). Hirota's and Sankaran's fits are best used as READINGS of how wide
  Earth's water ecotones are.

## 5. Placement under the node: the slope's own climate

- **(a) Height — the lapse rate per 16 m cell.** `climate.rs:411` [S code] with each cell's own height; the seasons' anomalies
  over the four 2° cells (`ClimateGrid::reading`, no cell edge) [S code]. Cures the speckle: the class change becomes the contour
  of the cell's own climate. Same function on both hosts (SL10), no data crosses. The anomalies' whole-kelvin rounding (being
  cured) remains the one coarse input.
- **(b) Soil water — α per cell.** The game's α is `min(1, P/PET)` from the aridity byte (`node()`, `alpha`) [S code]; BIOME1's
  α is AET over equilibrium evaporation from a soil bucket (point_laws §6) [2]. B221's Manabe bucket (`bucket_year`, capacity =
  soil depth × 0.15 m/m, a named calibration) [S code] at each cell's soil depth (`soil.rs`) gives `α = ΣAET/ΣPET`: thin
  soil on a crest drier, a deep hollow wetter — the trees in the gullies of a dry range. Closes; the node's own class moves with
  it (a planet-wide reading for the owner).
- **(c) Aspect — the slope's sunlight.** Allen, Trezza & Tasumi 2006 (Agric. For. Meteorol. 139, 55–73) [2]: the day's
  extraterrestrial beam on any slope, aspect and latitude in closed form, with a slope rule for the diffuse part; McCune & Keon
  2002 (J. Veg. Sci. 13, 603) [2]: the same as a heat-load index; Bennie et al. 2008 (Ecol. Model. 216, 47–59) [2]: explicit (per
  cell) and implicit (the slope–aspect distribution of a site) microclimate models checked on temperature and soil moisture. The
  forest-steppe pattern (forest on poleward slopes, steppe on equatorward) is radiation lowering PET and keeping soil water [2,
  Mongolian studies]. **Price**: the game's PET is temperature-only (`pet_mm_yr`: Earth's land mean × Tetens) [S code], so aspect
  enters only by a law change at the cell — a radiation term (Priestley–Taylor's form) scaled by the slope's beam ratio, and a
  diffuse split law (Erbs et al. 1982 [M]); the season's sun per cell is held (`season_sun_w_m2`) [S code].
- **The fold.** A coarser rung reads the mean of the finer shares (B227). Planet-wide only the 128 m tiles stand (B217), so the 8
  km node's share is the mean over its 128 m cells; the 16 m-to-128 m closure must be MEASURED as B228 did for the rock. A width
  (§1, §8 Q3) wider than the 128 m cell's relief makes the share near-linear in height and the closure small (EST).

## 6. How the floor reads a continuous share

- **The expected outcome.** For a cell with bioclimatic variables `x`, let `B(x)` be BIOME1's rule exactly as built (form +
  kept types). The share of outcome `k` is `s_k = E[1{B(x) = k}]` over the cell's spread (the years of §1, or none). With a
  coherent offset `δ ~ N(0, σ²)` on the season's air (and on α), a Gauss–Hermite quadrature of 5–9 points evaluates `B` 5–9
  times — the law itself never softened. With no spread `s_k` is 0/1 at a point.
- **The floor.** `Floor = Σ_q w_q · floor(form(x_q), kept(x_q), green(x_q), aet(x_q), moss(x_q))` — the floor's five shares
  stay a partition of one; at the forest's edge the broad litter falls as the forest outcome's weight falls, and the grass's
  living cover rises in its place. Cai's green share read per cell at the cell's own air (it reads T and the deficit) [S code].
- **The B233 trap.** A 0/1 share per 16 m cell drawn as a cell plane is a 16 m STAIRCASE — a lattice line. So either the share
  is evaluated where the shader reads the cell's interpolated fields (a smooth, sharp contour), or a width (§1/§8 Q3) spans
  several cells. Both judged by renders at several heights (B233).
- **Linearity keeps the rungs one view**: the floor at a coarser rung is the mean of the finer floors because `Floor` is linear in
  the weights (B227), whatever the width rule.

## 7. What closes, and the price

| Item | Closes on held fields? | New data / SL6 | Cost | Sources |
|---|---|---|---|---|
| (a) air per 16 m cell, closed form + anomalies | YES, exactly | none | one form a cell, 16 seasons | [S code] |
| TREELIM per cell | YES | none | in (a) | [2] |
| (b) α by the bucket at the cell's soil | YES (named 0.15 m/m) | none | a bucket a cell is up to ~8 000 steps (64 years × 16 × 8) — tabulate per node over (soil depth, air offset) and interpolate; error measured | [S code] |
| (c) aspect via the slope's sunlight | NO without a PET law change | none | closed-form integrals × 16 seasons a cell | [2] |
| year-to-year spread σ_T, σ_α | NO — named calibrations | none | 5–9 evaluations a cell | [2]/[M] |
| dispersal width (Clark et al. 1999 kernels [M]) | named calibration | none | a ~100 m convolution over 3×3 tiles (B85) | [M] |
| Sankaran / Hirota / Hogg fits | as functions yes; as laws for any body no | none | trivial | readings only |
| the 8 km and 128 m folds | YES (means) | none | a closure measurement (B228-type) | — |

## 8. Questions for the owner (recommendations)

- **Q1. Each 16 m cell's air from the closed form at its own height (§5 a), TREELIM and BIOME1 per cell.** *Recommend YES first*:
  it cures the mountain speckle and every node-edge step, keeps BIOME1 as published, and moves no data. Bench maps on three
  bodies, then renders.
- **Q2. α by BIOME1's own definition — AET/PET from B221's bucket at each cell's soil depth (§5 b).** *Recommend YES, benched
  with Q1*: the game's `min(1, P/PET)` is not the paper's α; this keeps the law as stated and gives the dry ranges' trees in the
  hollows. The node class map moves planet-wide: the before/after maps are a reading for you.
- **Q3. The width at the cell.** (a) none: the per-pixel contour, sharp but following the ground; (b) the years' spread as NAMED
  Earth calibrations (B176 Q2 lets Earth's plant laws be the stated model) — Conrad 1941 for the rain read at source, a σ_T
  source still to be found — with "share of years = share of ground" a STATED choice (no law found); (c) a dispersal kernel
  (Clark et al. 1999) — tens of metres, cannot widen a plain's ecotone. *Recommend: research a σ_T source and Conrad at source
  now; bench (a) and (b) side by side with renders; (c) only if (b) is refused.*
- **Q4. Aspect by the slope's sunlight (§5 c).** *Recommend: bench after Q1–Q2* — a PET law change at the cell (radiation term ×
  the slope's beam ratio, a diffuse split law); the strongest believable pattern in dry mountains (forest on poleward slopes).
- **Q5. Earth's water fits (Sankaran, Hirota, Hogg).** *Recommend: READINGS only* (B38) — checks of the bench's ecotone width,
  never the law (fire and grazing are not held; each fit is one region's PET).
- **Q6. The krummholz band.** *Recommend: register* — no closed share law on held fields; its look comes with the trees' assets.

## 9. The two spreads read at source (B241, 2026-11-11)

Both read in full from the published pages (downloaded outside the repo, read as page images). Marks as above.

### 9.1 Conrad 1941 — the rain's year-to-year spread [S]

V. Conrad, "The variability of precipitation", Mon. Weather Rev. 69(1), 5–11 (January 1941; Pennsylvania State College).

- **Definitions (p. 5).** With the mean yearly sum `p̄` and the yearly sums `pᵢ`, `εᵢ = pᵢ − p̄`; the "absolute average variability"
  `v_a = Σεᵢ/n` (printed without the absolute bars; `Σεᵢ` is nought by definition, so the mean ABSOLUTE departure is meant —
  a reading); the "relative variability" `v_r = 100·v_a/p̄`, "the best measure of variability". It is a MEAN ABSOLUTE
  DEVIATION in percent of the mean, not a standard deviation.
- **§1, Table 1 (p. 5–6).** The stations grouped by yearly sum (0–200, 201–400, … > 4 000 mm; 360 stations in all, §4), the
  groups' means fit `v_a = 36 + 0.13·p̄` (mm), "the normal relation" over the whole earth.
- **§2, Tables 2–4 (p. 6), THE CURVE USED.** `v_r = 3 600/p̄ + 13` would be infinite at no rain; nature's is finite, so
  `v_r = A/(p̄ + B) + C` with `A = 3 600`, `C = 13` and `B = 60` (Fig. 1: the summed |obs − calc| over 0–200 mm is least
  "between B = 50 and 60, nearer to 60"). Table 4's definitive values: 73 % at no rain, 35 % at 100 mm, 26 % at 200 mm, 19 % at
  400 mm, 16 % at 1 000 mm, 15 % at 1 500–2 000 mm, 13 % at 8 000–12 000 mm. Past ~1 500 mm the spread no longer depends on
  the sum ("must be explained geophysically, not statistically").
- **§3–§4 (p. 7).** The ANOMALIES (observed less normal) are regional, positive ones 2.3 times the negative on average, the
  largest +53 % (Malden Island: mean 727 mm, `v_r` 71 %), "high anomalies very frequent in dry regions" — NOT in the curve.
  The data: E. Biel 1929's world table.
- **Closes on held fields: YES.** It reads the mean annual rain alone (the node's row). A NAMED Earth calibration (Biel's
  stations). What it does not give, stated in the build: the years' DISTRIBUTION (the lognormal is a stated choice, matched
  to Conrad's mean absolute deviation exactly: `E|X − μ|/μ = 2·(2Φ(s/2) − 1)`, so `s = 2·Φ⁻¹(½ + v_r/400)` — `s` 0.95 at no
  rain, 0.45 at 100 mm, 0.21 at 1 000 mm); the regional anomalies; the body's own weather (B148: the home planet's storms
  calm — its years may vary less than Earth's; nothing held says how much).

### 9.2 The air's year-to-year spread: Huybers & Curry 2006 [S]

P. Huybers & W. Curry, "Links between annual, Milankovitch and continuum temperature variability", Nature 441, 329–332 (2006).

- **What it measures (p. 1, Methods).** NCEP–NCAR's 2 m air, 1948–2002, every grid point; Thomson's multitaper method with
  three windows; the monthly anomalies' continuum `P(f) ∝ f^(−β)` between two months and 30 years; energy in °C² per spectral
  bandwidth `ds` (one over the record's years).
- **The two relations (p. 1, Fig. 1e).** The spectra binned by their energy at the annual period `P₁` (bins of 0.2 in
  log₁₀, ~780 spectra each): `β = −0.26·log₁₀P₁ + 0.81` (cross-correlation −0.98), and for `P₁ > 1` the mean continuum
  between periods of 1.1 and 30 years `log₁₀P̄ = 0.58·log₁₀P₁ + 2.05` (0.99). "Analysis of an instrumental compilation …
  yields similar relationships." The authors' reading: the continuum is the response to the deterministic insolation
  forcing — a place's year-to-year spread follows the size of its year's cycle.
- **THE SIGN [S figure, ARITH].** The letter prints `+2.05`; its own Fig. 1e puts the binned continua at 10⁻³–10⁻¹ °C² ds⁻¹
  for `P₁` of 1–100, which only `−2.05` gives (`+2.05` gives 10²–10³). Read as `−2.05`. No erratum was searched for.
- **THE UNITS [EST].** A sinusoid of amplitude `A₁` (variance `A₁²/2`) spreads over the three tapers' band `2·NW = 4`
  bandwidths, so `P₁ ≈ A₁²/8`: an equatorial sea's 1 K reads log₁₀P₁ ≈ −0.9 and a high continent's 20 K ≈ 1.7, as Fig. 1a's
  colours read. An inference, stated.
- **THE YEAR'S MEAN.** `σ² = Σₖ P(fₖ)·H(fₖ)²` over the record's frequencies `fₖ = k/55` yr⁻¹ (`k` = 1…330), `P` the power law
  through `P̄`, `H` the twelve months' mean (`sin(πf)/(12·sin(πf/12))`). ARITH: `A₁` 1 K → σ 0.38 K (the months' 0.48), 5 K →
  0.83 K (1.41), 12 K → 1.29 K (2.66), 20 K → 1.67 K (3.91). Earth's readings [M] for the scale: the tropical seas' annual
  means 0.2–0.4 K, a mid-continent's (Kansas) ~0.8–1.0 K, Siberia's ~1.2–1.5 K — the law reads within about a third, a
  reading, never a fit (B38).
- **Closes on held fields: YES** — the annual harmonic of the climate record's sixteen seasons per 2° cell (held on both
  hosts, read over the four cells round a point). Its form is body-free (the year's cycle → the years' spread); its two
  pairs of constants are a NAMED Earth calibration (NCEP 1948–2002). Stated limits: under `P₁ = 1` (`A₁` < 2.8 K) the letter
  gives no `P̄` and the line is carried on (an extrapolation); El Niño's energy and the ice's memory are not in it; the
  coherent offset of a whole year is the ANNUAL mean's spread (the months' own, larger, would shift every season at once —
  a stated choice of the narrower).
- **Considered and not taken:** Hasselmann 1976's stochastic climate model (needs the weather's forcing noise, not held);
  Hansen, Sato & Ruedy 2012's maps of the seasons' standard deviation (data, not a function); the continentality indices
  (Conrad 1946, Sumner 1953 — a seasonal range, not the years' spread); Neilson's regime frequencies (need the weather's
  record).

### 9.3 What the build changed from the study (found while building)

- **The air.** §0 item 3 and §5 (a) named `T = t_mean + t₂·P₂(sin φ) − Γ·(z − datum)`. Since generator 27 a body with air writes
  its rows from the seasons' chain (`seasons::chain`: the climate cells' annual air at the datum read over the four cells,
  less `Γ·(z − datum)`). MEASURED at the 1 134 held 16 m nodes: the old closed form missed the rows' byte by −2.1 K at the
  median (−4.8 … +2.2 K, p1–p99); the chain's law read from the record (the seasons' mean at the datum) misses it by −0.3 K
  (−1.8 … +0.6 K) — the byte's whole kelvin and the record's. The bench uses the chain's law; no data crosses.
- **The demand.** The chain's PET is Priestley–Taylor's at the datum's air under the season's energy, the same for every
  height in a 2° cell. At a cell's own height the law's own share `Δ/(Δ + γ)` at its air and pressure scales it under the
  same energy (the chain's net radiation holds no height term): 10 K colder and 1 500 m up reads ~0.8 of the datum's.

## 10. The bench (B241, 2026-11-11) — the ecotones per 16 m cell on the stored home planet

A READING: nothing drawn by the game, nothing written to the store, nothing crosses, the world does not move. Code:
`crates/terrain/src/substance/ecotone.rs` (under the float fence; 8 tests by name) and `crates/bins/examples/ecotone_bench.rs`
(modes `count`, `list`, `stands`, `planet`). The stored world read through a copy-on-write clone of the home planet's store, the
cluster down. Pictures in `~/Downloads/voxeldust_ecotones_2026-11-11/`.

**What runs at each 16 m cell.** Its air at its own height (§9.3), each season's air the record's datum air less `Γ·z` (6.29
K/km); its soil by `soil::tile_ground` on the stored 16 m tile (the steady depth; a hollow and the river's belt the gathered
depth, `h₀·ln(1 + (ρr/ρs)·P₀·t/h₀)` = 5.85 m at the body's age; bare rock none), the bucket `depth × 0.15 m/m`; its rain and
demand the four nodes' rows blended bilinearly (no node edge), the demand carried to its own air by Priestley–Taylor's share;
BIOME1 + TREELIM (`kept_types`, `plant_climate`) on the cell's own seasons; the floor (`floor::floor`) on its outcome. Per node a
TABLE of α, the green share and the demand over the air (0.25 K), the rain's factor (0.1 in its log) and the capacity (a third
of an octave); a cell blends its four nodes' tables.
- **(a) the law's sharp edge**: each cell's shares the area of its 4 × 4 sub-samples of the cells' interpolated air and capacity
  in each outcome (the edge where a shader drawing the law per pixel would put it); the 4 m detail pictures draw it per pixel.
- **(b) the years' spread**: each cell's shares the expectation over `δT ~ N(0, σ_T²)` (§9.2) and a lognormal rain factor (§9.1),
  independent (a STATED choice; the years' air and rain correlate on Earth), by an equal-probability quadrature (8 × 8 strata,
  refined three times by halves toward any change of outcome, the outer strata probed in their tails). Gauss–Hermite was
  REFUSED: its few unequal weights draw a step outcome's share as terraces (with 7 points the share jumps by up to 0.46).

**THE STANDS.** The eight of the earlier benches, and two by rule from the 1 134 held 16 m nodes (`list`): the TREELINE node of the
largest relief over its ring whose 3 × 3 block is held (4 732 306) and the FOREST–GRASS node on the flattest ground whose block
is held (7 675 559, ring relief 31 m). The desert world (`Planet(17782101822166660494)`): its store holds NO fine tiles
(`count`: no 128 m, no 16 m) — no second body at 16 m.


**THE PICTURES** (`~/Downloads/voxeldust_ecotones_2026-11-11/`, per stand `eco_<node>_…`): `forms` (full size, 16 m a pixel) and
`forms_half` — the life form today per node | per cell (a) | per cell (b), the same colours, a hillshade, a 4 km bar; `floor_half`
— the forest floor's five shares the same way; `alpha_half` — α today | α per cell | the forest's share (b); `detail` — a 2 km
window at 4 m a pixel (today | (a) the law per pixel | (b) the shares blended); `section_treeline` and `section_forest_edge` —
the height along the row holding the most ecotone cells of that kind, filled with (a)'s forms, three strips under it; `oblique`
— the bench's own voxel-space view from the south (heights ×1.5; not the client's drawing), today | (b). `eco_OVERVIEW_first_look.png`
stacks the six to see first; `eco_summary.txt` the numbers.

### 10.1 The numbers per stand

| stand | heights m | land changing form (a) / (b) % | no form past 0.9 (a) / (b) % | (b) treeline width: horizontal m p50 (p25–p75) / in height m | (b) forest–open width horizontal / height m | B233 boundary on node edges today · (a) · (b); longest straight run today/(a)/(b) cells | fold: forest share mean |Δ| (a)/(b) (at the 16 m mean capacity) | client path forest |Δ| mean / p99 | table |Δα| p99 / form flips | cost µs a cell / (b) evaluations |
|---|---|---|---|---|---|---|---|---|---|---|
| 4731088 | -13–4932 | 51.1 / 53.1 | 9.0 / 50.7 | 454 (163–733) / 285 (73–421) | 42 (30–125) / 21 | 100.0 % · 0.09 % · 0.10 % ; 121 / 17 / 22 | 0.127 / 0.130 (0.114 / 0.124) | 0.0150 / 0.1344 | 0.0600 / 0 | 605.9 / 1044.4 |
| 4732306 | -60–4932 | 71.0 / 73.4 | 14.3 / 53.7 | 318 (92–605) / 165 (40–389) | 44 (32–1876) / 24 | 100.0 % · 0.17 % · 0.16 % ; 100 / 18 / 22 | 0.217 / 0.183 (0.184 / 0.136) | 0.0183 / 0.1443 | 0.1055 / 3 | 385.7 / 1006.0 |
| 7675559 | -14–126 | 24.5 / 36.6 | 26.9 / 69.9 | — (—–—) / — (—–—) | 55 (40–57) / 20 | 100.0 % · 0.15 % · 0.11 % ; 644 / 18 / 10 | 0.277 / 0.228 (0.148 / 0.230) | 0.0001 / 0.0009 | 0.0013 / 2 | 352.1 / 894.6 |
| 168007 | -20–2215 | 24.0 / 19.4 | 9.1 / 77.5 | 43 (31–331) / 23 (11–128) | 64 (48–6168) / 42 | 100.0 % · 0.09 % · 0.09 % ; 34 / 20 / 17 | 0.189 / 0.221 (0.150 / 0.137) | 0.0036 / 0.0619 | 0.0436 / 1 | 376.2 / 982.9 |
| 1272 | 427–3734 | 24.4 / 25.2 | 11.9 / 83.2 | 183 (72–532) / 74 (30–317) | 152 (55–3176) / 70 | 100.0 % · 0.16 % · 0.14 % ; 91 / 17 / 16 | 0.158 / 0.171 (0.134 / 0.142) | 0.0051 / 0.0535 | 0.0282 / 2 | 762.4 / 1545.0 |
| 5121968 | 138–5512 | 59.8 / 56.0 | 3.2 / 70.4 | 402 (299–544) / 278 (230–333) | 560 (161–3743) / 210 | 100.0 % · 0.20 % · 0.24 % ; 82 / 18 / 18 | 0.046 / 0.069 (0.046 / 0.070) | 0.0322 / 0.1890 | 0.1164 / 3 | 706.5 / 840.3 |
| 4862131 | -23–4691 | 47.3 / 47.6 | 12.6 / 73.6 | 102 (50–415) / 50 (23–246) | 71 (39–785) / 37 | 100.0 % · 0.09 % · 0.11 % ; 98 / 16 / 17 | 0.134 / 0.118 (0.117 / 0.113) | 0.0176 / 0.1626 | 0.1198 / 3 | 973.8 / 1250.5 |
| 22095 | 517–3821 | 40.8 / 44.2 | 18.5 / 78.3 | 243 (89–579) / 101 (34–345) | 69 (44–4988) / 38 | 100.0 % · 0.16 % · 0.14 % ; 100 / 22 / 19 | 0.223 / 0.228 (0.187 / 0.165) | 0.0085 / 0.0972 | 0.0605 / 1 | 1108.9 / 1354.2 |
| 8791739 | 1264–3547 | 68.1 / 55.2 | 26.5 / 72.3 | 358 (125–779) / 140 (44–418) | 45 (34–286) / 24 | 100.0 % · 0.15 % · 0.14 % ; 90 / 18 / 19 | 0.335 / 0.217 (0.291 / 0.276) | 0.0069 / 0.0271 | 0.0241 / 0 | 897.4 / 1746.4 |
| 3297085 | -12–2784 | 16.1 / 30.9 | 10.9 / 91.0 | 307 (201–452) / 208 (158–261) | 120 (42–387) / 49 | 100.0 % · 0.12 % · 0.11 % ; 63 / 17 / 13 | 0.155 / 0.208 (0.155 / 0.208) | 0.0160 / 0.1128 | 0.0587 / 0 | 304.5 / 712.4 |

Read: "land changing form" — the soil-mantled ground whose dominant form differs from today's node's; "no form past 0.9" — the
mixed ground; the widths — where the forest's share (b) lies in (0.1, 0.9), `0.8/|∇s|` across the ground and the height
crossed along the share's gradient, by the open side's kind (the treeline: tundra or the polar desert; else the forest's edge
against grass, scrub or desert); B233 — the dominant form's boundary edges between 16 m cells that lie on a node's edge (by
chance 2 of 1 535 grid lines, 0.13 %) and the longest straight run of boundary along one grid line; the fold — each 128 m cell evaluated alone (its
own height, place, soil) against the mean of its 64 16 m cells, and the same at the 16 m cells' mean capacity; the client's
path — §10.3; the table — α by the blended node tables against the bucket solved at the cell's own place (401 cells a stand).

**THE REGIONAL WIDTH** (three water-limited stands run again with one more reading: each block node's mean forest share over its
soil, `0.8/|∇s̄|` across the block's centre — crude, three nodes a side): the plain 7 675 559 — today a node's step, (a) 47 km,
(b) the forest's share 0.23–0.25 in EVERY node (~1 000 km by the gradient: the whole region one mixed mosaic at a quarter
forest, the gullies wooded in wet years); 168 007 — (a) 19 km, (b) 62 km; 5 121 968 (a mountain block, the reading mixed with
its treeline) — (a) 176 km, (b) 98 km. Earth's readings [2/M]: Hogg's aspen parkland spans `P − PET` from 0 to −15 cm/yr, a band
of ~100–300 km across the Canadian prairies; the prairie–forest border tens of km to ~100 km. So where the rain changes slowly the
years' spread widens a water-limited edge to many tens of km — past Earth's on the flattest gradient (a reading, B38; the
share-of-years choice is what sets it). At 16 m the edge is the soil's mosaic (40–150 m, the table's forest–open column).

### 10.2 What the pictures show (the owner's look owed)

- **The per-node squares are gone at every stand.** Today each 8 km node is one form (the treeline a square, the forest an
  L-shaped block on the plain); per cell the forms follow the ground — forest up the valleys, tundra on the spurs, the polar
  desert on the summits, the edge a smooth contour at 4 m (the detail pictures: no 16 m staircase), the spread a soft band.
- **The treeline (B241 (1)) is the clearest gain**: the class change follows the slope's own contour; under the years' spread
  the forest thins over 100–450 m across the ground and 50–285 m of height (the medians at the eight stands with a treeline;
  4 731 088: 454 m / 285 m, 5 121 968: 402 / 278 m) — Earth's treeline ecotone is "tens to hundreds of metres" (§3), so the
  spread's width is of Earth's order (a reading, B38). Under (a) the edge is the law's contour, within one 4 m pixel.
- **The land changing its dominant form against today's node: 16–71 % (a), 19–73 % (b)** of the soil-mantled ground, most in
  the mountains (the node's one air stood for 2–5 km of relief). Two stands turn today's grass node into forest per cell (8 791
  739: grass 88 % → broadleaf 46 % and conifer 25 % under (a)) — the bucket keeps the wet season's water into the dry one
  (BIOME1's α above `min(1, P/PET)`) and the demand falls with the cell's height; others turn forest to grass (§ the mosaic).
- **THE SOIL'S α (B241 (2)) DRAWS A 16 m MOSAIC in seasonally dry forest climates**: a convex crest's steady soil (0.1–0.4 m,
  15–60 mm of bucket) keeps less water through the dry season than a hollow's or the alluvium's (5.85 m, 877 mm), so the crests
  read grass or scrub and the hollows forest — "the trees in the gullies", but at EVERY 16 m crest (the cross-sections' fine
  stripes; at stand 4 732 306 most of today's broadleaf node reads grass). Two Earth facts the bucket omits [M, to be read]:
  trees draw on the WEATHERED BEDROCK under thin soil (rock moisture, Rempe & Dietrich 2018, PNAS 115, 2664), and a tree's roots
  reach laterally over about its crown (Schenk & Jackson 2002) — a cell's water is its neighbourhood's. Neither closes on held
  fields today; registered as the step's open question (§10.5).
- **On the plain (7 675 559)** the sharp edge (a) is a smooth, ragged curve set by the rain blended between the nodes and the
  soil's mosaic; the spread (b) mixes the whole 24 km window (forest share 0.2–0.5 everywhere: Conrad's rain spread over a weak
  gradient is many kilometres wide, as §1 predicted), with forest in the gullies in wet years.
- **α per cell** (the α pictures): below the node's `min(1, P/PET)` on thin crest soils, above it in the hollows and where the
  bucket carries the wet season into the dry one; nought (black) where no season thaws (the summits: the polar desert either
  way).
- **The coast**: today's sea nodes draw NO cover on their land cells (black in today's panel at 4 732 306); per cell the land of
  a sea node reads its own form.
- **B233 — THE NODE'S SQUARES ARE GONE, TWO LINES REMAIN, NEITHER THIS STEP'S OWN.** The counts above: the per-cell boundary lies
  on node edges near chance (0.09–0.24 % of its length against chance's 0.13 %; today 100 %), and no long axis-aligned run
  (13–22 cells against today's 34–644, the node's edge). By look:
  (1) WHERE THE RAIN DECIDES (a water-limited edge — every cell, crest or hollow, on one side of an α limit), the edge follows
  the 8 km RAIN FIELD read bilinearly between the node centres, not the ground: long, smooth, nearly straight km-scale runs that
  ignore the valleys (stand 5 121 968's scrub zone, a block 8 km tall whose sides run straight for ~5 km; stand 168 007's
  scrub–broadleaf diagonal). (b) softens them; it does not remove the block's outline. The air's edges (the treeline) follow
  the ground everywhere. A cure belongs to the rain (a law of the rain at the cell's own place and exposure, or a non-lattice
  read of the 8 km field) — the owner's question (§10.5).
  (2) THE 16 m GROUND'S TILE BORDER: at stand 1 272 an east–west edge runs straight along the border between two stored 16 m
  tiles (cell row 512): the two tiles' ground differs in texture there, so the steady soil and the bucket jump — the fine
  tiles' disagreement B231 designed a cure for (`fine_border_cure.md`), not built. The ecotone draws what the ground holds.
  The bare rock is drawn per 16 m cell (its share from `soil::tile_ground`), so its patches show the cell in the 4 m detail —
  the rock's own drawing, not this step's.

### 10.3 The cost, and the client's path

- **(b) per cell** costs 710–1 750 law evaluations (8 × 8 strata, three refinements, the kept types' changes refined too):
  300–1 100 µs a cell on one core (the machine shared with two other solves), 80–290 s a 16 m tile — a bench's price, NOT a
  client's. The whole bench: ten stands in 89 min on three threads, 2.0 GB at most.
- **THE CLIENT'S PATH (measured)**: (b)'s expected shares tabulated ONCE PER NODE over the air (0.5 K) × the bucket's capacity
  (32 columns) — 0.2–0.6 s a node on one core — and each cell reads its four nodes' tables bilinearly: 0.07–0.16 µs a cell
  (20–40 ms a 16 m tile); against the per-cell expectation the forest's share differs by 0.0001–0.032 at the mean, ≤ 0.19 at
  p99 (the cell's own seasons against its node's, in the mountains). (a) needs the α table (0.1–1.2 s a node) and ~16 law
  evaluations a cell (sub-samples) or one a pixel in a shader.
- **The α table** (0.25 K × 0.1 in the rain's log × a third of an octave of capacity): |Δα| at p99 0.001–0.12, the form flipping
  at ≤ 3 of 401 sampled cells (α at a limit).

### 10.4 The fold (B227, B228): the 128 m level cannot evaluate the shares alone

Each 128 m cell evaluated alone misses the mean of its 64 16 m cells by 0.05–0.34 in the forest's share (mean over a stand;
(a) 0.05–0.34, (b) 0.07–0.23), and still by 0.05–0.29 at the 16 m cells' mean capacity: the forms are a STEP function of the cell's air and bucket, so the mean of the steps
over a 128 m cell's own spread of soil and height is not the step at the mean. The far rungs must fold the 16 m shares
(B227's rule) where the 16 m tiles stand; where only the 128 m tiles stand (B217) a 128 m evaluation errs by that much — OPEN
(a closure in the B228 manner: the 128 m cell's distribution of capacity and height, or the per-node share table read with the
128 m cell's own spread).

### 10.4b The node level, planet-wide: BIOME1's own α moves the forms (B241 (2), a reading for the owner)

Each land node's form under today's α (`min(1, P/PET)` from the aridity byte) against BIOME1's own α from B221's bucket at the
node's soil depth (`substance::node`'s; the row's rain and PET, the record's seasons) — a ONE-IN-101 SAMPLE of the 8 871 936
nodes (the full pass and its maps wait for the macro solve running beside, as ruled; `ecotone_bench planet`): the nodes with no
soil (bare rock, the weathered face, salt, ice: 8.05 % of the land nodes' area) carry no cover and are kept apart; of the
soil-mantled land 24.3 % CHANGES ITS FORM. BROADLEAF 34.1 % → 11.9 %, GRASS 33.4 → 45.6 %, SCRUB 31.0 → 41.2 %, conifer 0.9 →
0.5 %; the moves broadleaf → scrub 11.6 % and broadleaf → grass 10.4 % of the land. α after less before: p10 −0.33, p50 −0.03,
p90 +0.002. THE CAUSE IS THE DEFINITION, NOT THE SOIL: the same bucket at a fixed 150 mm (BIOME1's own water balance's capacity
[M]) changes 31.4 % — a bucket's `ΣAET/ΣPET` can never pass `min(1, ΣP/ΣPET)` (a full bucket spills its wet season's surplus),
and the home planet's 55° tilt puts its rain and its demand in different seasons. The old node form read α's upper bound.
THE MAPS (`eco720_planet_forms_before.png`, `…_after.png`, `…_changed.png` — grey where unchanged, the new form's colour where
changed —, `eco720_planet_alpha_before.png` / `…_after.png`; stacked in `eco_OVERVIEW_planet_alpha_change.png`, top to bottom;
the stands' colours) are drawn from the 247 600 nodes under a 720 × 360 map's pixels alone (a picture's worth, light: 3.5 s);
their own census over those nodes leans to the high latitudes (38.1 % changing, broadleaf 44.6 → 8.7 %) — the one-in-101 sample
above is the unbiased one. The south polar continent's broadleaf (the tilt's warm summer pole) turns to grass whole; the
coasts' broadleaf fringes go. The full 1 440-wide pass (`ecotone_bench planet OUT TAG 1440 2`, ~2 GB, a minute or two on two
threads) is left for when the macro solve beside it has ended.

### 10.5 Recommendation

- **The width: (b), the years' spread**, read through THE PER-NODE TABLE of expected shares (§10.3): it hands the treeline over
  by Earth's order of width with both spreads read at source and closing on held fields, it never softens BIOME1, and it costs a
  client ~0.5 s a node and ~20 ms a tile. (a) stays the control (sharp, believable along the ground, no staircase at 4 m).
- **What the client needs (no new data, no SL6):** the climate record (held: each season's air at the datum, its shares, sun,
  humidity), the rows (rain, PET by the aridity byte), the 16 m tile (heights → air by the lapse, the steady soil by
  `soil::tile_ground` → the bucket), the charter's words (the lapse's, Priestley–Taylor's `c_p`, `μ`, `p_s`, the scale height,
  the age); per node the α/green/PET table then the expected-share table, both hosts by the one function (SL10); per cell the
  bilinear read; the floor's shares read the same way (the table carries the expected floor).
- **Owed before it is drawn:** (1) the owner's look — at the node level BIOME1's own α turns two-thirds of today's broadleaf
  land to grass and scrub (§10.4b); (2) THE ROOT ZONE — the 16 m soil's bucket alone draws a crest-by-crest
  mosaic in dry-season forest; whether the bucket reads the rock moisture under thin soil or the roots' reach (§10.2) is the
  owner's question; (3) the far rungs' fold (§10.4); (4) the share-of-years choice and the lognormal/independence choices (§9) stay
  stated; (5) Huybers & Curry's sign and units are an inference [EST] (§9.2).


## 11. The ecotones in the client's own drawing (2026-11-12) — a bench switch, renders before and after

The owner cannot judge maps; this carries §10's cheap path into the client's textured drawing behind a switch. CLIENT-ONLY:
no wire, no store write, no world change; unset, the picture is today's byte for byte (the texel words take `None` and the
kinds' sums add nought). Code: `crates/client/src/ecotone.rs` (new; 2 tests by name), four hooks in `crates/client/src/
substance.rs` (`texel_words_plants`, the field in `material_map_at`), one line in `chunks.rs` (the charter's words, kept only
with the switch on), `pub mod ecotone` in `lib.rs`.

**THE SWITCHES** (`VD_BENCH_ECOTONE`): `sharp` (the law at each sample), `spread` (the years' spread, BIOME1's own α from the
bucket), `spread-today-alpha` (the spread with today's `min(1, P/PET)`), `node` (BIOME1 at each node's own row — today's
classes, read through this module so the two switches below can draw them), `soil` (today's plants, the soil switch alone).
`VD_BENCH_ECOTONE_FLOOR=1`: a forest outcome's ground is the floor's by its laws (`substance::floor`: broad-leaf litter and
needle litter by their kinds, the moss by the wet ground's moss kind, bare soil the rest) in place of leaf-green plants.
`VD_BENCH_ECOTONE_SOIL=1`: each texel's bare rock is its fine cells' by the steady soil law (`terrain::soil`) in place of its
nodes' exposure, the plants on the soil-mantled cells alone.

**HOW A TEXEL READS** (a material texel is `3.875 · 2^rung` m): per node a table of each kind's expected share over the air
(0.25 K; 0.05 K for `sharp`) × the bucket's capacity (33 columns), the years' rain in nine equal strata and the air's spread
a Gaussian over the table's own rows (the law itself at each row, never softened); a texel samples the finest ground held —
16 m tiles at rungs 0–6, 128 m tiles to rung 8 (4–8 points a side, each the bilinear height and capacity of four cells) —
reads its four nodes' tables at each sample and takes the mean (B227's fold by subsampling). PAST RUNG 8 (a texel over 1 km:
ground farther than ~110 km from the eye by B125's pixel rule), or where no fine tile is held, EACH NODE IS READ ONCE AT ITS
OWN ROW'S HEIGHT AND SOIL — no fold; and rungs 7–8 fold 128 m cells, which §10.4 measured 0.05–0.34 off the 16 m mean in the
forest's share. So the views from 2 m to ~10 km altitude are 16 m-folded out to ~28–55 km where the 16 m tiles are held,
128 m-folded to ~110 km, node-read beyond; from orbit everything is node-read.

**THE COST.** The frame: none of its own (no shader, no texture and no draw changes; the words are built once a piece on
the builders' threads; the captures' frame times, 70–400 ms on a machine shared with two solves, moved with the load, not the
switch). The build: a material map 10–55 ms with a spread variant against ~1 ms in the node control (5 000–6 500 maps a login), a node's table
40–160 ms once (800–1 100 nodes a mountain view) — under the same load (a reading taken by a timer in the capture build,
since removed: the client's library reads no clock); the time to a whole view rose from ~40–80 s to ~100–250 s.

**THE CAPTURES** (`~/Downloads/voxeldust_ecotone_renders_2026-11-11/<stand>_<height>_<variant>.png`; the window's path —
the reconstruction at 0.67, the one geometry pass, the library built29, the clouds on and HELD at one second with the waves
so a pair differs only by the switch; the star 55–64° up except the forest–scrub stand's 10–12°): four new stands over §10's
— `treeline_4731088`, `forestscrub_5121968`, `mosaic_4732306`, `rainline_168007` — at ~2 m, 120 m, 1 km and 10 km, the
pinned forest stand at 1 km and one pinned orbit; 16 m tiles held at all four. Variants: `today`; `spread` (plants only);
`node-floor`, `spread-floor`, `alpha-floor` (today's α), `sharp-floor`; and each with `-soil`.

**WHAT THE PICTURES SHOW.**
1. **The plants alone change almost nothing.** `today` against `spread` at the rain-line stand: 1.7 display levels at the
   mean, 2 % of the ground's pixels past 6 — the drawing's plant kinds are near one colour (grass 0.060/0.081/0.028, scrub
   0.090/0.100/0.047, broadleaf 0.073/0.094/0.051, conifer 0.107/0.123/0.070 linear), and a forest is drawn as leaf-green
   ground (no canopy, B227; no litter placed, B232). An ecotone between forest, grass and scrub CANNOT be judged in today's
   drawing; hence the floor switch.
2. **Three of the four stands are bare rock today, whatever the plants.** The mountain nodes' node law reads whole rock
   (the steep rise / `E ≥ 2·P₀`), so the client caps the plants at nought: the treeline, the forest–scrub edge and the
   mosaic stands are grey rock with bed stripes in every variant without `-soil`. Hence the soil switch (B228's per-cell
   split, unbuilt in the game) — with it the same views carry cover on every soil-mantled cell.
3. **THE TREELINE (`treeline_4731088_1km`, the `-soil` set).** `node-floor-soil`: one lichen-yellow over the whole view
   (today's node class). `sharp-floor-soil`: the tundra's yellow above a dark conifer floor (moss) in the valley, the edge
   a clean line along the slopes' contours. `spread-floor-soil`: the same handed over gradually down the slope — the
   believable one; 8.2 levels from the node control at the mean, 43 % of the ground past 6. At 10 km the block reads
   olive-brown in the valleys under pink-grey heights against today's striped rock.
4. **THE CREST MOSAIC (`pinned_forest_1km`, today | `spread-floor`).** Today: one even green. With BIOME1's own α and the
   16 m soil: a brown-and-green ripple over the whole plain — litter (forest) in the hollows, grass on every crest, at the
   ground's own 50–150 m grain. It follows the terrain (no lattice), and it is exactly §10.2's finding: the owner's
   question whether a plain should read as this weave.
5. **BIOME1's α FROM ORBIT (`pinned_orbit`).** The central landmass turns from grey-green to tan (its broadleaf nodes read
   grass and litter); a straight north–south edge that today divides it from the pink land east of it nearly vanishes.
6. **The rain line (`rainline_168007`).** `node-floor` against `spread-floor` at 1 km: the cover goes a paler, browner
   olive, smoothly — no square and no line found in the frame (4.2 levels); `alpha-floor` 3.9 levels from it. The straight
   km-long rain edge of §10.2 is not in these frames' foreground: NOT SHOWN, neither confirmed nor cleared by a render.
7. **The forest–scrub stand** stood at dusk (the star 10–12° up, its pose's own hour): too dim to judge; reported, not used.

**DEFECTS SEEN** (each looked at; B233):
- **Rings at the rung handovers under the soil switch** (`treeline_…_1km_*-soil`: faint circular arcs lower left and right):
  a texel's bare share is the mean of 4–8 samples a side, so its resolution steps where the pieces' rung changes — a seam
  of the bench's subsampled fold (B227), not in `today`.
- **A straight edge where the fine tiles end** (`treeline_…_120m_*-soil`, upper left: the cover stops on a horizontal and
  a vertical line): past the held 16 m/128 m tiles a texel falls back to its node's whole rock. Today's own picture carries
  a straight tint step on the same line (a rung's edge in the rock).
- **Camouflage blotches near the eye** (`rainline_…_120m_spread-floor`): where two kinds share a texel (scrub and litter)
  the drawing shows each by its texture's height in hard-edged, polygonal patches (B218's blend) — today's picture has the
  same patches between plants and rock; a mixed floor multiplies them (the floor study's R6).
- **In `today` itself**: the beds' stripes over every mountain; straight rectangles of tile blocks and a straight
  province edge from orbit; faint piece-lattice lines in the rock at `mosaic_…_1km_today` (right side).
- One capture taken before its ground had loaded was retaken; the same-frame rule holds for clouds and waves, the star
  moved ≤ 0.2° inside a pose's set.

**READ WITH CARE.** The moss is drawn with the wet ground's moss kind (no feather-moss scan is in the library); the scrub,
the desert and the tundra keep today's plants (their floors by law are bare soil with shrub assets, not drawn); the soil
switch gives a node with no soil kind the moderate soil. The far fold is as stated above (128 m to ~110 km, node-read
beyond). The capture client is `target/bench-bin/client-ecotone3`.

## Sources

- Smith, B. et al. — LPJ-GUESS documentation (`web.nateko.lu.se/lpj-guess/guess.pdf`), §3.1, §4.6 [S].
- Smith, B., Prentice, I. C. & Sykes, M. T. 2001, Glob. Ecol. Biogeogr. 10, 621–637, appendix (area-based establishment) [S].
- Sitch, S. et al. 2003, Glob. Change Biol. 9, 161–185 [M]. Haxeltine, A. & Prentice, I. C. 1996, Glob. Biogeochem. Cycles 10 [M].
- Prentice, I. C. et al. 1992, J. Biogeogr. 19, 117–134 (via macroBiome 0.4.0, point_laws §6) [2].
- Neilson, R. P. 1986, Science 232, 27–34 [2]; 1993, Ecol. Appl. 3, 385–395 [2]; 1995 (MAPSS), Ecol. Appl. 5, 362–385 [M].
- Allen, C. D. & Breshears, D. D. 1998, PNAS 95, 14839–14842 [2]. Camarero, J. J. & Gutiérrez, E. 2004, Clim. Change 63 [2].
- Hogg, E. H. 1994, Can. J. For. Res. 24, 1835–1845 [2]; 1997, Agric. For. Meteorol. (DOI above) [2]. Conrad, V. 1941 [2].
- Körner, C. & Paulsen, J. 2004, J. Biogeogr. 31, 713–732 [2]. Paulsen, J. & Körner, C. 2014, Alpine Botany 124, 1–12 [2].
- Harsch, M. A. & Bader, M. Y. 2011, Glob. Ecol. Biogeogr. 20, 582–596 [2]. Bader, M. Y. et al. 2021, Ecography 44 [2].
- Rita, A. et al. 2023, Ecol. Evol. (topoclimate and treeline) [2]. Gosz, J. R. & Sharpe, P. J. H. 1989, Landscape Ecol. 3 [2].
- Ward, D., Wiegand, K. & Getzin, S. 2013, Oecologia 172, 617–630 [2]. Sankaran, M. et al. 2005, Nature 438, 846–849 [2].
- Hirota, M. et al. 2011, Science 334, 232–235 [S, main text]. Staver, A. C. et al. 2011, Science 334, 230–232 [2].
- Allen, R. G., Trezza, R. & Tasumi, M. 2006, Agric. For. Meteorol. 139, 55–73 [2]. McCune, B. & Keon, D. 2002, JVS 13 [2].
- Bennie, J. et al. 2008, Ecol. Model. 216, 47–59 [2]. Erbs, D. G. et al. 1982, Solar Energy 28 [M]. Hasselmann, K. 1976 [M].
- Clark, J. S. et al. 1999, Ecology 80, 1475–1494 (seed dispersal kernels) [M]. Cai, W. et al. 2025, Commun. Earth Environ. [S code].
- Conrad, V. 1941, Mon. Weather Rev. 69(1), 5–11 [S, §9.1]. Huybers, P. & Curry, W. 2006, Nature 441, 329–332 [S, §9.2].
- Abramowitz, M. & Stegun, I. A. 1964, Handbook of Mathematical Functions, 7.1.26 (the error function) [M]; Acklam, P. J.
  2003, an algorithm for the lower tail quantile of the normal distribution (rational forms) [M].
