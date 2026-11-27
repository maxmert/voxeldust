# The canopy cover by law: how much ground the trees cover, and how a forest's edge is laid out — sources (2026-11-26)

Read-only study for rulings B291/B292. No code was changed, built or run. Read against `crates/terrain/src/forest.rs`,
`crates/terrain/src/substance.rs` (`cover`, `fapar_max`, `kept_types`), `crates/terrain/src/substance/ecotone.rs`,
`crates/client/src/ecotone.rs` (`FOREST_CHANCE`, `Field::forest_at`), and the two earlier studies, which are cited and not
repeated: `docs/investigation/2026-11-25/forest_sources.md` (the stand) and `docs/investigation/2026-11-11/ecotone_sources.md`
(the ecotones, the bench §10).

**Marks.** [S] read at source here (the paper's own text, a model's own code). [2] second-hand (an abstract, a later paper, an
index page; "unread" where only memory or a citation stands behind it — to be read before anything is built). [M] our
modelling: an inference, a composition of laws, or arithmetic done here.

**Finding in one paragraph.** (1) Earth's published water laws for tree cover are BOUNDS, continuous in the water: Sankaran's
African upper bound rises linearly with rain and reaches canopy closure near 650 mm; below the bound the cover is set by fire
and herbivory, which the game does not hold. (2) Earth's observed cover is BIMODAL (forest ~75–80 %, savanna/open woodland
~15–20 %, boreal modes at ~0/20/45/75 %) because of fire (and permafrost, waterlogging) — not because of water alone; in a
world without fire closed forests double (Bond et al. 2005). (3) The game already holds the modern optimality form of the
water–energy bound (Cai et al. 2025's green share, the descendant of BIOME3/4's NPP-optimal LAI and of Eagleson's
water-limited canopy density). (4) The forests shrank to a third because the per-cell law reads the trees' water from each
16 m cell's REGOLITH bucket; Earth's ecosystems size their ROOT ZONE to the climate's own dry-season deficit (Gao 2014;
Wang-Erlandsson 2016) and draw water from weathered rock below thin soil. (5) The spatial layout at an edge has a universal
law: when a cover probability changes smoothly through space, the connected canopy ends in a FRACTAL hull (dimension 7/4)
whose width grows as the gradient's −4/7 power, with fragments beyond it and gaps behind it (gradient percolation; Gastner
et al. 2009; Juhász & Oborny 2019) — "patches thicken into the closed forest" is this law, and it never draws a line.
(6) Self-organised dryland patterns (spots → labyrinths → gaps → closed cover as rain rises) are published but dynamic (PDEs
stepped to a steady pattern), not per-place functions.

---

## 1. The question and what the game has

**The ruling.** B291: both densities are right in their places; a CLOSED forest never begins at a line — from the open land
the forest comes as patches that thicken into the concentrated forest. B292: research a canopy-cover law (how tree cover
grows with rain and soil water from open land through savanna and woodland to a closed canopy, and how its edges are laid out),
read at source, then bench against `pairs_g30far/core_sheet.jpg` and `edge_sheet.jpg`.

**What the game computes today** [S code]:
- **The node's cover** (`substance::cover`): BIOME1's dominant life form (`kept_types`, Prentice et al. 1992) and its share =
  Liebig's minimum of Cai et al. 2025's green share (`fapar_max`: the smooth minimum of the water limit
  `f0·P·cₐ(1−χ)/(1.6·D·A₀)` and the light limit `1 − z/(k·A₀)`) and the soil-mantled share. With `k = 0.5` the share of
  ground the leaves cover is taken as fAPAR itself.
- **The stand** (`forest::stand`): every crown tiles the node's share as a Boolean union, `N_c = −ln(1 − c)/(A_c + Σ s_i·A_i)`;
  heights by Klein 2015 on `P − PET`, crowns by Jucker 2017, sizes by Fraver 2008, the mix by LPJ-GUESS.
- **The trees** (`forest::tree_at`): hashed Matérn II points at 2 m; a point's chance = stems × its area × `local`; with
  `Edge::Cells` (B291) `local` is the cell's forest chance.
- **The per-cell law** (`substance/ecotone.rs`, B241): each 16 m cell's air at its own height; BIOME1's α = ΣAET/ΣPET from a
  Manabe bucket whose capacity is the CELL's soil depth × 0.15 m/m; the years' spread (Huybers & Curry's air, Conrad's rain)
  turned into a share of outcomes, and "the share of years is the share of ground" — a STATED CHOICE with no source
  (`ecotone_sources.md` §1, §9). `FOREST_CHANCE` is that share for the forest forms.

**The measured problem** (B292, the status file): (a) with each cell's own bucket α the forests fall from 17.8 to 6.7 % of the
land; (b) near a margin the years' share gives open woodland that never closes, even in a listed forest CORE; (c) on flat land
the per-cell soil plane (bilinear 16 m cells, sharpened by the class threshold) draws the 16 m grid (B233). The earlier bench
already traced (a): "THE CAUSE IS THE DEFINITION, NOT THE SOIL" — a bucket's α can never pass `min(1, ΣP/ΣPET)`, the 55° tilt
puts rain and demand in different seasons, and even BIOME1's own fixed 150 mm bucket moves 31.4 % of the land
(`ecotone_sources.md` §10.4b).

**The home planet** (status file, B100/B101): land rain 423 mm/yr at the median, 279–591 mm between the 10th and 90th
percentiles, 2.2 % under 250 mm; a 55° tilt (out-of-phase rain and demand, a warm summer pole; B148).

---

## 2. The laws

### 2.1 Sankaran et al. 2005 — the water bound on woody cover (African savannas) [S, full text]

- **Equation.** The 99th-quantile upper bound of woody cover, `Cover(%) = 0.14·MAP − 14.2` (MAP in mm/yr), valid from 101 mm
  (trees "typically absent below 101 mm") to the breakpoint **650 ± 134 mm** (516–784 mm) where "MAP is sufficient for woody
  canopy closure"; above it the bound no longer depends on MAP (it reaches ~77 % at 650 mm, [M] arithmetic).
- **Variable.** Projected woody cover: "the percentage of ground surface covered when crowns are projected vertically" —
  exactly the game's crown share.
- **Calibration body.** 854 African sites, MAP 132–1 185 mm, plots > 0.25 ha or transects > 100 m; a bent-cable piecewise
  linear model by nonlinear quantile regression (0.90–0.99 quantiles). **Excluded**: riparian, seasonally flooded and run-on
  sites (depressions) and sites with groundwater access, "because MAP is not a relevant descriptor of water availability" —
  i.e. Earth's hollows hold MORE trees than the bound.
- **Below the bound**: a regression tree (161 sites, 45.2 % of variance): below ~350 mm cover is low; above it frequent fire
  (return < 10.5 yr) lowers cover, except on very sandy soils (deeper percolation below the grass roots). No herbivore effect
  generalised. "If disturbances by fire, browsers and humans were absent, then large sections of the African continent would
  switch to a wooded state."
- **Domain and caveat.** Tropical Africa (PET ~1 500–2 000 mm, [2] unread figure); the authors themselves flag temperate
  savannas with winter rain as possibly different. MAP-only; one continent's PET and disturbance regime (Lehmann 2014 below).
- **Determinism.** A closed function of the place's rain — deterministic.
- **Home planet** [M]: at 279 / 423 / 591 mm the African bound gives 24.9 / 45.0 / 68.5 % — every percentile under the 650 mm
  closure. Read with care: the planet's forests stand where PET is far lower than Africa's, so a MAP law under-reads them;
  a PET-normalised reading (closure at `P/PET ≈ 650/1 700 ≈ 0.38` if African PET is ~1 700 mm) is OUR inference, not
  Sankaran's.

### 2.2 Bimodal tree cover, fire, and alternative states (tropics)

- **Staver, Archibald & Levin 2011, Ecology 92** [S, accepted manuscript]: MODIS MOD44B (500 m) against TRMM rain (0.25°),
  sub-Saharan Africa at eight scales 500 m–100 km. The frequency of tree cover has maxima at ~15 % and ~80 % with a minimum
  near 60 % (the split 60–62.5 % at every scale); intermediate cover (50–75 %) rare. Savanna occurs up to ~2 000 mm, forest
  down to 800–1 000 mm; bimodal between 1 000 and 2 000 mm at all scales; rainfall limits cover below ~1 000 mm. Fire present
  improves GAM fits (54–76 % of variance). Fire spreads only where tree cover is below ~40 % (Archibald et al. 2009,
  Hennenberg et al. 2006). Their model: `dG/dt = μS + νT − βGT`, `dS/dt = βGT − ω(G)·S − μS`, `dT/dt = ω(G)·S − νT`
  (grass, saplings, trees; `ω(G)` a sigmoid sapling-recruitment rate falling with grass, i.e. with fire); interior equilibria
  where `ω(G) = μν/(βG − ν)`, stable where `ω′ > f′` — up to two stable states. Rates are illustrative, not calibrated.
  "Scale-invariance of these results suggests that processes that produce these patterns operate locally."
- **Staver, Archibald & Levin 2011, Science 334** [2]: the same bimodality on three continents (1 000–2 500 mm, < 7 dry months);
  only fire separates the states there.
- **Hirota et al. 2011** [S, main text]: three states — forest ≥ 60 %, savanna 5–60 %, treeless < 5 % — and logistic
  regressions of the probability of each state against rainfall (Table S3, unread: the coefficients are in the SOM only). Their
  probability is the FRACTION OF 1 km² PIXELS in each state at a given rain — a share of GROUND, unlike the game's share of years.
- **Lehmann et al. 2014** [S]: 2 154 sites on three continents; tree basal area against effective rainfall scales alike in
  Africa and Australia but the intercepts and 95th quantiles differ, almost no relation in South America — "a single model
  cannot adequately represent savanna woody biomass across these regions". A warning against adopting any one continent's fit.
- **Bond, Woodward & Midgley 2005** [2, abstract]: a DGVM run without fire — closed forests would cover 56 % of vegetated grid
  cells instead of 27 %.
- **Bucini & Hanan 2007** [2, unread]: African savanna tree cover against rain, fire, herbivory and soils at continental scale —
  the same water-bounded picture. **Berdugo et al. 2020** [2, unread]: dryland ecosystem attributes shift abruptly at aridity
  thresholds — readings for the planet's dry band, not for its forests.
- **Determinism.** The states need a disturbance history (fire); deterministic only as a share-of-ground probability (Hirota)
  whose coefficients are an Earth fit with Earth's fire regime.
- **Home planet** [M]: no fire law exists, so these bimodal states have no cause in the game; they are READINGS of how Earth's
  landscapes partition cover, and of why a fire-free world closes its canopy wherever water allows.

### 2.3 High latitudes and the forest–grassland moisture line

- **Scheffer, Hirota, Holmgren, Van Nes & Chapin 2012** [S, PMC full text]: MOD44B (500 m) against CRU's mean July temperature
  (0.5°); latent-class mode tests. Modes: treeless (tundra or steppe, ~0 %), sparse woodland (~20 %), dense woodland (~45 %),
  boreal forest (~75 %); ~10, ~30 and ~60 % rare. "Boreal forest shows no gradual decline in tree cover toward its limits" —
  it becomes less resilient instead. Sparse woodland "especially in continental areas with continuous permafrost and saturated
  soils"; the probability of forest rises with precipitation; fire suggested for the ~60 % instability.
- **Abis & Brovkin 2017** [S]: boreal TCF (MODIS VCF) against eight variables; states treeless < 20 %, open woodland
  20–45 %, forest > 45 %; the environment fixes the state uniquely in ~95 % of cases; alternative states on ~5 % of the boreal
  area; e.g. at MAR ~400 mm and mean minimum −7 °C (eastern North Eurasia) both forest and open woodland occur; temperature
  variables exert the strongest control; peaks ≥ 18.19 points apart against 5.77 points of internal variability.
- **Hogg 1994; Hogg & Hurdle 1995** [S, 1995 full text; 1994 abstract]: on the western Canadian prairies the climate moisture
  index `CMI = P − PET` (1951–80 normals, PET by Jensen–Haise, cm/yr): **forest where CMI > 0; aspen parkland — "patches of
  trembling aspen interspersed with grassland" — where 0 > CMI > −15 cm; grassland below −15 cm, "trees absent except along
  water-courses"**. Moisture tracked the boundary better than any thermal variable. Hogg 1997 [2]: the zero isoline holds
  with Priestley–Taylor or simplified Penman–Monteith PET too.
- **Domain.** Earth's boreal belt and the Canadian prairie; Hogg's band in cm of one PET law. Deterministic per place (a
  function of `P − PET`), but a regional fit.
- **Home planet** [M]: the game holds `P − PET` per node (Klein's input, `forest::p_minus_pet_mm`); mapping the forest nodes'
  CMI against Hogg's 0 / −150 mm band is a cheap READING for the bench. Abis's 400 mm boreal case sits at the planet's
  median rain.

### 2.4 Eagleson's water-limited canopy density (ecological optimality) [S via Salvucci & Eagleson 1992; originals 2]

- **The water balance** (Eagleson 1978; as restated and corrected by Salvucci & Eagleson 1992, MIT Parsons Lab report 335)
  [S]: Poisson storms (gamma-distributed depths, exponential durations and intensities), Philip infiltration, Brooks–Corey soil;
  the equilibrium soil saturation `s₀` solves `E[P_A] = E[ET_A] + E[R_SA] + E[R_gA]` with
  `E[ET_A] = m_ν·[(1 − M)·E[E_s] + M·E[E_v]]`, `E[E_v] = k_v·ē_p/α` (interstorm transpiration at the unstressed rate).
  Fourteen parameters: `ē_p`, `T_A`; `M` (canopy density = vegetated fraction), `k_v` (transpiration over potential
  evaporation), `h₀`; soil `k(1)`, `c`, `n_e`, `ψ(1)`; storms `m_tb`, `m_tr`, `κ`, `m_PA`, `m_τ`.
- **Hypothesis 1** [S]: on a short time scale the canopy density settles where the equilibrium soil moisture is greatest,
  `∂s₀/∂M = 0` (equivalently `∂E[ET_A]/∂M|_s = 0`) → `M₀`. Found "in excellent agreement" with Beaver Creek, Arizona.
  **Hypothesis 2** (`k_v` optimal) has NO ROOT — the published figures came from "an error in computer programming" (their
  §2.3.1). Hypothesis 3 (the soil evolves to maximise `M₀`) untested there.
- **Eagleson & Segarra 1985** [2, abstract]: trees and grass competing for water and light, optimality for both canopy densities
  and both plant coefficients; one tree–grass equilibrium, matching savannas in Sudan and the Transvaal; the monocultures
  (grassland, forest) unstable. Hatton, Salvucci & Wu 1997 [2, unread] review the theory's mixed support.
- **Determinism.** Deterministic, but needs storm statistics (arrival rate, duration, depth) and soil hydraulic parameters the
  game does not hold; the implicit solve per place is heavy. **Home planet**: not computable on held fields today [M].

### 2.5 Canopy cover from LAI in vegetation models; the game's Cai law

- **LPJ / LPJmL** [S, code: `src/tree/fpc_tree.c`, `src/tree/establishment_tree.c`, `par/lpjparam.cjson`, `par/pft.cjson`]:
  foliar projective cover `FPC = CA·n_ind·(1 − e^(−k·LAI_ind))`, `k` (`lightextcoeff`) 0.5 for temperate/boreal trees, 0.6
  for tropical evergreen and temperate summergreen; tree FPC held at `fpc_tree_max = 0.95` (a CAP, refused as a law by B23);
  establishment `k_est·(1 − e^(−5(1 − FPC_tree)))·(1 − FPC_tree)/n_est` — saplings only on ground the trees leave. LAI comes
  from carbon allocation under water stress: a time-stepped HISTORY, not a function of the place (Sitch et al. 2003 [2]).
- **BIOME4** (Kaplan; BIOME3 = Haxeltine & Prentice 1996 [2]) [S, code `biome4.f`, `competition2`, `newassignbiome`]: each
  PFT's LAI is the one that maximises its NPP under the water balance (a steady state); the woodland/savanna/parkland classes
  are thresholds on the dominant woody PFT's optimal LAI and NPP — e.g. temperate summergreen: woody LAI < 2.0 → grassland;
  LAI < 3.0 or > 180 fire days, where the grass's NPP passes the trees' → the mixed class (savanna); else forest; tropical
  raingreen: LAI < 2.0 → grass, < 3.6 beside a tropical grass → savanna; temperate conifer: NPP < 140 g C/m²/yr → grass, LAI
  < 1.2 → open conifer woodland; the mixed class with a boreal woody PFT is "boreal parkland". As FPC with `k = 0.5` [M]: LAI
  1.0 / 1.2 / 2.0 / 3.0 / 3.6 → 0.39 / 0.45 / 0.63 / 0.78 / 0.83 — the same 45–80 % band where Earth's forest mode begins.
- **Cai et al. 2025, as built** [S code]: the green share is the smooth minimum of a water limit linear in the year's rain and a
  light limit, fitted to MODIS's 95th percentile of the yearly greatest fAPAR — an UPPER envelope, like Sankaran's 99th
  quantile, and the closed-form descendant of BIOME3/4's NPP-optimal LAI. It is TOTAL green cover (trees and grass); the game
  already reads it as the stand's crown share (a named interim in `forest.rs`).
- **Home planet** [M]: Cai's share is already computed per node; at the place it needs the place's air and water only.

### 2.6 The trees' water: the root zone sized by the climate, not by the regolith

- **Wang-Erlandsson et al. 2016** [S]: "vegetation optimises its root zone storage capacity to bridge critical dry periods".
  The moisture deficit `D(t_{n+1}) = max(0, D(t_n) + ∫(F_out − F_in) dt)` with `F_out = E` (evaporation) and `F_in = P`
  (+ irrigation; where annual E exceeds P the long-term mean `E − P` is added to `F_in`); `S_R = max D` over each year; the
  L-year value by Gumbel, `S_R,L = S̄_R + σ_SR·(y_L − y_n)/σ_n`, `y_L = −ln(−ln(1 − 1/L))`. Best evaporation when the return
  period is **~2 yr** for deciduous broadleaf forests, grasslands, shrublands; **~10–20 yr** for evergreen needleleaf forests,
  woody savannas, savannas; **~60 yr** for evergreen broadleaf, deciduous needleleaf and mixed forests — "short vegetation
  types adapt to average years, forests to extreme years". Calibration body: satellite evaporation 2003–2013, CRU/CHIRPS rain.
  Gao et al. 2014 [2]: the same mass-curve method at catchments, 20-year return period.
- **Root profiles** — Jackson et al. 1996 [2], `Y = 1 − β^d` (d in cm), with LPJmL's values [S code]: temperate C3 grass β 0.93
  (95 % of roots above 41 cm), temperate needleleaved tree 0.976 (123 cm), temperate broadleaved summergreen 0.966 (87 cm),
  boreal needleleaved 0.95 (58 cm) [M arithmetic]. Walter's two layers in law form: grasses the topsoil, trees deeper.
- **Rock moisture and lateral roots** [2, unread]: trees draw on weathered bedrock under thin soil (Rempe & Dietrich 2018); a
  tree's roots spread laterally over about its crown or more (Schenk & Jackson 2002); rooting depth follows infiltration depth
  on uplands and the water table in lowlands (Fan et al. 2017).
- **Determinism.** `D` and `S_R` close on held fields [M]: the record's seasons' rain and PET shares (`Place::rain_share`,
  `pet_share`), the year's AET by the game's own runoff law (`climate::runoff_mm_yr`, Turc–Pike: `AET = P/√(1 + (P/PET)²)`)
  spread over the seasons by PET's shares, and the years' spread already named (Conrad) for the Gumbel step.
- **Home planet** [M, illustration]: a node with P = PET = 500 mm has AET 354 mm; if its dry half-year holds 60 % of PET and
  20 % of the rain, its dry-season deficit is at least 0.6·354 − 100 = 112 mm — against 15–60 mm in a crest's regolith bucket
  (0.1–0.4 m × 0.15) and BIOME1's 150 mm. A bucket that bridges the deficit carries the wet season into the dry one, so its α
  rises toward `min(1, ΣP/ΣPET)` — the trees' α (and the forest's extent) moves back toward today's node law (17.8 %), how
  far is the bench's reading.

### 2.7 Self-organised patterns in water-limited land

- **Klausmeier 1999** [S]: `∂W/∂T = A − LW − RWN² + V·∂W/∂X`, `∂N/∂T = RJWN² − MN + D∇²N` (water W, biomass N; rain A,
  evaporation L, uptake R, yield J, loss M, downhill flow V, dispersal D); non-dimensionally `a = A·R^½·L^(−3/2)·J`,
  `m = M/L`, `v = V·L^(−½)·D^(−½)`. Bare ground always stable; a vegetated state exists when `a ≥ 2m` (bistable). On slopes a
  Turing-like instability gives stripes below a critical `a` (wavelength rising as rain falls). Tree values (semi-arid; A 250–
  750 mm): a 0.077–0.23, m 0.045, v 182.5 → predicted tree stripes 23–67 m (observed 70–190 m). **On flat ground no regular
  pattern forms; irregular mosaics come from slight topography amplified** — 1 cm of relief made plant density vary 90-fold.
  Home planet [M]: with his tree constants the vegetated state needs `A ≥ 2M·L^½/(J·R^½) = 294 mm/yr`; the median 423 mm passes.
- **HilleRisLambers et al. 2001** [S, abstract]: the infiltration feedback (plants raise infiltration) plus runoff redistribution
  suffice for patterns on flat ground; slope and heterogeneity not essential.
- **Rietkerk et al. 2004** [S]: as rain falls the sequence is **homogeneous cover → gaps → labyrinths or stripes → spots →
  (catastrophic shift) bare**; arid patterns at 1–100 m; savannas: "isolated spots of trees and shrubs in grass matrix
  (10 to 100 m)" (Lejeune et al. 2002). **Rietkerk et al. 2002** [2]: on flat ground at 200–550 mm, spots 5–20 m, labyrinth
  bands 10–50 m, gaps 5–20 m. **Deblauwe et al. 2008** [2]: periodic patterns "ubiquitous at the interface between arid and
  semi-arid regions".
- **Scanlon et al. 2007** [2, abstract]: along the Kalahari rainfall gradient (tree cover 65 % → 4 %) the tree-canopy clusters
  follow POWER LAWS; a cellular automaton with a GLOBAL water constraint (the mean cover set by rain) and LOCAL facilitation
  reproduces them, without criticality. **Kéfi et al. 2007** [2]: power-law patch sizes in three Mediterranean drylands,
  truncating under heavy grazing near desertification. **Caylor, Scanlon & Rodriguez-Iturbe 2004** [2]: vegetation in a
  semi-arid New Mexico basin organised along the channel network's flow paths ("feasible optimality").
- **Determinism.** All are dynamic (PDEs or automata stepped to a steady pattern, the result depending on the start); none is a
  closed function of the place. The ONE per-place statement they share: the pattern's cover follows the water budget, and its
  placement follows the water's redistribution (run-on, topography).

### 2.8 Gradient percolation — the geometry of every edge [S]

- **Gastner, Oborny, Zimmermann & Pruessner 2009** [S]: let the occupancy probability change smoothly along a gradient,
  `p(x) = p₀ − g·x`, each site drawn independently (the gradient random map), or let colonisation/extinction rates change along
  it (the gradient contact process, clustered). In every case the CONNECTED patch (the forest) ends in a hull of fractal
  dimension **7/4**; fragments lie beyond it, gaps behind it; the hull's width `w ∝ g^(−4/7)` and length `u ∝ g^(−3/7)`
  (in lattice units); the hull sits near the percolation threshold (0.5927 for site percolation on a square lattice, step 1).
  A piñon–juniper hillside (Sandia Mountains, Google Earth, 748 × 1 106 cells) shows the same 7/4 at 10–100 m, its woody
  density rising from ~0.25 to ~0.7 over less than 200 m, the density at its hull ~0.60 at step 1 (the threshold) and ~0.48 at
  step 2. The paper's motivating description is the owner's picture: "inside the
  forest zone a relatively high cover of forest is interspersed with gaps of various sizes … the average gap size increases
  toward the edge, where small gaps become large enough to coalesce … farther uphill the sizes of fragments decrease and the
  forest vanishes."
- **Juhász & Oborny 2019** [S, arXiv]: the same laws with fine-scale heterogeneity added (obstacles of any abundance,
  snapshots or long-term averages): width `v ∝ g^(−φ)`, `φ = ν/(1 + ν) = 4/7` from percolation's correlation exponent
  `ν = 4/3` (Sapoval, Rosso & Gouyet 1985 [2]); the exponents are universal.
- **The continuum form** [2]: for overlapping discs (a Boolean crown field — the game's own stand law), the covered fraction at
  which the crowns connect is `φ_c = 1 − e^(−η_c) ≈ 0.676` (`η_c ≈ 1.12809`, Mertens & Moore 2012).
- **Earth's fragments** — Saravia et al. 2018 [S, PMC text]: forest patch sizes (MODIS VCF ~231 m, forest at 20–40 % cover
  thresholds) follow power laws with exponent 1.90–2.01 (global mean 1.967; isotropic percolation's 2.055); Taubert et al. 2018
  [2]: tropical fragments alike on three continents, near the percolation critical point.
- **Determinism.** The gradient random map IS per place: a smooth probability field and one independent draw per site — the
  game's hashed points already are that draw.
- **Home planet** [M, illustration; the prefactor is O(1) and unknown]: with a site one canopy crown apart (~6.9 m at 210 canopy
  trees/ha), a treeline edge whose cover falls 0.8 over 454 m (`ecotone_sources.md` §10.1, the (b) median) has
  `g ≈ 0.012` per site and a fractal fringe ~12 sites ≈ 90 m wide; the same fall over 20 km of plain gives `g ≈ 2.8·10⁻⁴` and a
  fringe ~110 sites ≈ 750 m wide.

### 2.9 The treeline's structure

- **Harsch & Bader 2011** [2]: four forms — DIFFUSE (density falling gradually; growth limited by the season's warmth; the only
  form in equilibrium with temperature, and the one that advances most), ABRUPT, ISLAND (clusters), KRUMMHOLZ (wind, snow, ice
  dieback). **Bader et al. 2021** [2, abstract]: describe an ecotone by its SPATIAL pattern (cover decline and clustering →
  "diffuse" or "discrete") and its STATURE (height decline and shape change → "gradual" or "abrupt"); both mainly read
  establishment and mortality. **Körner 2012** [2]: the ecotone from the closed forest's edge (timberline) through the last
  groups of upright trees (treeline) to the crippled outliers (tree species line), tens to hundreds of metres.
- **In the game** [S code]: TREELIM (Paulsen & Körner 2014) at each cell's own air, with the years' spread (B241 (b)) — the
  owner liked this edge (B291: "patches on the hollows and slopes with meadow between"). Stature decline and krummholz have no
  law on held fields (`ecotone_sources.md` §3).

---

## 3. How each law lays out an edge, and what it needs per 16 m cell

| Law | Patches | Edge width | Patches → closed canopy | Needs per 16 m cell | Per place? |
|---|---|---|---|---|---|
| Sankaran bound [S] | none of its own (a mean) | the rain's gradient (km–100 km) | the bound reaches closure at ~650 mm | rain only (run-on sites excluded = hollows hold more) | yes (Earth fit) |
| Staver/Hirota states [S] | the share of 1 km pixels in each state | the logistic's rain width (100s of mm) | bistable, fire-driven | rain, fire (not held) | probability only |
| Scheffer/Abis [S] | modes 0/20/45/75 % | — | no gradual decline toward limits | July air, permafrost, soil moisture, fire | readings |
| Hogg CMI [S] | parkland "patches of aspen in grassland" | the CMI's 0 → −15 cm band | forest at CMI > 0 | P − PET (node), watercourses | yes (Earth fit) |
| Eagleson `M₀` [S/2] | none (a mean density) | the climate's gradient | `M₀ → 1` in wet climates | storms, soil hydraulics (not held) | yes, heavy |
| LPJ / BIOME4 / Cai [S code] | none (a mean) | the climate's gradient | FPC → 1 − e^(−k·LAI) | air, water, light (Cai: held) | Cai yes |
| Root zone by deficit [S] | — (sets the trees' water) | — | wet cores reach `min(1, P/PET)` | seasons' rain/PET shares (held) | yes |
| Klausmeier / Rietkerk [S] | spots, labyrinths, gaps, stripes 5–190 m | sequence over the rain gradient | gaps close into homogeneous cover | slope (v), rain, micro-relief | no (dynamic) |
| Scanlon / Kéfi [2] | power-law clusters | — | clusters merge as rain rises | a dynamic CA | no (dynamic) |
| Gradient percolation [S] | fragments beyond, gaps behind | `∝ |∇p|^(−4/7)` sites; hull dimension 7/4 | connected above `p_c` (discs `φ_c` 0.676) | a smooth `p(x)` + one draw per site | **yes** |
| Topographic run-on (Klausmeier; Sankaran's exclusion; Hogg's watercourses; Caylor) | groves in hollows and along flow paths | the relief's scale (50–500 m) | wet hollows close first | upslope area (multiple-flow), slope | yes (the game's B221 wetness law) |
| Aspect (`ecotone_sources.md` §5 c) [2] | forest on poleward slopes | the slope's scale | — | slope, aspect, the season's sun (held) | yes, a PET law change |

The per-16 m-cell facts the recommended form needs: its height (air by the lapse — held), its upslope area by multiple flow and
its slope (the wetness law — held for the wet ground and the gully snow), later its aspect (the slope's beam — a law change);
NOT its regolith depth (that stays the grasses' and the floor's).

---

## 4. Recommendation — the lawful combination

**A. The trees' water: the root zone the climate sizes** [S law + M composition]. The trees' bucket capacity is `S_R` — the
largest accumulated deficit of the year's AET (the game's runoff law) spread by PET's seasonal shares over the seasons' rain,
taken at the forest kind's drought return period by Gumbel on Conrad's named spread (Wang-Erlandsson 2016's Earth readings as
NAMED calibrations: ~2 yr summergreen broadleaf, ~10–20 yr evergreen needleleaf, ~60 yr evergreen broadleaf and mixed) — not
the 16 m cell's regolith × 0.15. The regolith bucket stays the GRASSES' and the floor's (Walter's two layers in Jackson's root
profiles). BIOME1's α for the TREE types is the same bucket stepping (`ecotone::bucket_alpha`) at capacity `S_R`. This cures
B292 (a) (the forests' extent back toward the node law; the bench reads how far) and (c) (no 16 m soil field enters the trees,
so no 16 m grid). Earth's support: Sankaran's exclusion of run-on and groundwater sites, rock moisture, root profiles.

**B. The canopy's amount `c(x)`, continuous from 0 to 1** [S law + M composition]. `c(x)` = the game's own Cai green share
evaluated AT THE PLACE — its air at its height (B241 (1), held), the trees' water (A) plus its received water by the steady
wetness law already built (B221, O'Loughlin) on MULTIPLE-FLOW upslope area (Quinn's split, already used by the gully snow) —
and the soil-mantled share. No `FOREST_CHANCE` multiplies it on the water side: the water margin thins continuously by the water
law itself (Sankaran: woody cover rises continuously from ~100 mm; Hogg: the parkland band; LPJ: trees and grasses coexist by
FPC). BIOME1 keeps deciding the GROUND's dominant form and the kinds (the floor, the mix), but not whether trees stand: in a
grass-dominated biome trees stand at the cover the water allows — Earth's world-without-fire result (Bond 2005; Sankaran's
"large sections … would switch to a wooded state"). The cold edge keeps TREELIM at the cell's air with the years' spread (the
B241 edge the owner liked). The floor reads the same `c(x)` (litter under the crowns' share), so trees and floor stay one field.

**C. The layout: dither `c(x)` into crowns, never threshold a field** [S law + M]. Each hashed Matérn point keeps today's draw;
its chance becomes the stand's stems RE-TILED AT THE PLACE's own share — `N_c(x) = −ln(1 − c(x))/(A_c + Σ s_i·A_i)`, the stand
law's own tiling with the node's sizes and mix — times the point's area, so the Boolean union of crowns covers `c(x)` locally
(a reading owed: where that chance would pass one, the 2 m points cannot hold the stand and the cover saturates short of
`c(x)`). Consequences by law: below `φ_c ≈ 0.68` the crowns stand alone and in
clumps (the patches); near it the clumps join; above it a connected canopy with shrinking gaps (the concentrated forest); the
edge is a fractal hull (7/4) whose width follows `|∇c|^(−4/7)` — no straight line can form where `c(x)` is smooth, and the
hollows, valley floors and (later) poleward slopes carry the groves because `c(x)` carries their water. The far rungs fold the
MEAN of `c(x)` (B227), which a continuous field keeps far better than the step shares measured in `ecotone_sources.md` §10.4.

**D. Stated choices that remain.** (1) The return periods of `S_R` (Earth readings, Wang-Erlandsson 2016). (2) Trees at the
water-limited cover inside grass-dominated biomes — the fire-free world, until a fire law. (3) Cai's green share read as the
crowns' share (the existing interim in `forest.rs`). (4) The years' spread kept at the temperature edge only. (5) If flat margins
read too even, a dispersal clustering of the draws (a Thomas process on the species' seed shadow; Clark et al. 1999 [2, unread]) —
benched as a switch, not adopted blind.

**E. The bench (readings, not targets; B38).** Planet: the forest's extent (against 17.8 % node / 6.7 % per cell), the
distribution of `c` over land; `c` against rain beside Sankaran's bound, the forest nodes' `P − PET` beside Hogg's 0 / −150 mm,
`c` beside BIOME4's LAI classes. Edges: the hull's box-counting dimension (7/4 expected) and width against the local `|∇c|`;
B233 (no straight runs, no 16 m grid; the longest axis-aligned run as in §10.1). Renders (B246): `core_sheet` and `edge_sheet`
poses at 30 m, 150 m, 1 km and 10 km, before/after.

---

## 5. Open gaps

1. **Fire** — the cause of Earth's bimodal states (Staver, Hirota, Scheffer's ~60 % instability, Abis) and of the grass–forest
   edge in the 1 000–2 000 mm band; a fire law (Thonicke et al. 2001 [2]; LPJ-GUESS's §4.7, `forest_sources.md` §3) would turn
   the fire-free continuum into states. Registered; not needed for the owner's picture.
2. **Walter's partition** (Walker & Noy-Meir 1982 [2]; Eagleson & Segarra 1985 [2]; MAPSS, Neilson 1995 [2, unread]): which
   share of the water reaches the trees in a grass sward — the temperate grasslands without trees. A two-layer bucket on Jackson's
   profiles closes on held fields [M]; priced later.
3. **Aspect** — the slope's sunlight in the PET (`ecotone_sources.md` §5 c, Q4): the strongest believable patchiness in dry
   mountains (forest on poleward slopes); a law change at the cell.
4. **Stature at the treeline** (Bader 2021's "gradual vs abrupt") and krummholz: no law on held fields.
5. **Periodic dryland patterns** (Klausmeier, Rietkerk, Deblauwe): dynamic, start-dependent; a per-place emulation would be a
   stated choice. Relevant to the planet's semi-arid band, not its forests.
6. **The run-on's depth**: B221's steady wetness concentrates water strongly in hollows; whether the trees' extra water saturates
   (riparian groves) must be read on the bench.
7. **Unread at source**: Hirota's Table S3, Staver 2011 (Science), Scanlon 2007 and Kéfi 2007 full texts, Eagleson 1982 and
   Eagleson & Segarra 1985, Sitch 2003, Haxeltine & Prentice 1996, Hogg 1994/1997, Gao 2014, Jackson 1996, Clark 1999, Bader 2021,
   Harsch & Bader 2011, Mertens & Moore 2012, Taubert 2018 (exponent).

---

## Sources

- Sankaran, M. et al. 2005, *Determinants of woody cover in African savannas*, Nature 438, 846–849, doi:10.1038/nature04070 [S;
  CSIR copy https://researchspace.csir.co.za/server/api/core/bitstreams/2746efff-0d0c-4e06-9220-6b1896fcc20b/content].
- Staver, A. C., Archibald, S. & Levin, S. 2011, *Tree cover in sub-Saharan Africa: rainfall and fire constrain forest and savanna
  as alternative stable states*, Ecology 92, 1063–1072, doi:10.1890/10-1684.1 [S; CSIR copy
  https://researchspace.csir.co.za/server/api/core/bitstreams/a82fa3ac-aa65-431d-983b-8642d01e05ff/content].
- Staver, A. C., Archibald, S. & Levin, S. A. 2011, Science 334, 230–232, doi:10.1126/science.1210465 [2].
- Hirota, M., Holmgren, M., Van Nes, E. H. & Scheffer, M. 2011, Science 334, 232–235, doi:10.1126/science.1210657 [S, main text].
- Lehmann, C. E. R. et al. 2014, *Savanna vegetation-fire-climate relationships differ among continents*, Science 343, 548–552,
  doi:10.1126/science.1247355 [S; CSIR copy].
- Bond, W. J., Woodward, F. I. & Midgley, G. F. 2005, New Phytol. 165, 525–538, doi:10.1111/j.1469-8137.2004.01252.x [2].
- Scheffer, M., Hirota, M., Holmgren, M., Van Nes, E. H. & Chapin, F. S. 2012, *Thresholds for boreal biome transitions*, PNAS 109,
  21384–21389, doi:10.1073/pnas.1219844110 [S, https://pmc.ncbi.nlm.nih.gov/articles/PMC3535627].
- Abis, B. & Brovkin, V. 2017, *Environmental conditions for alternative tree-cover states in high latitudes*, Biogeosciences 14,
  511–527, doi:10.5194/bg-14-511-2017 [S].
- Hogg, E. H. 1994, Can. J. For. Res. 24, 1835–1845, doi:10.1139/x94-237 [2]. Hogg, E. H. & Hurdle, P. A. 1995, *The aspen parkland
  in western Canada: a dry-climate analogue for the future boreal forest?*, Water Air Soil Pollut. 82, 391–400 [S,
  https://www7.nau.edu/mpcer/direnet/publications/publications_h/files/hogg-1995-the.pdf]. Hogg 1997, Agric. For. Meteorol. 84,
  115–122, doi:10.1016/S0168-1923(96)02380-5 [2].
- Eagleson, P. S. 1982, Water Resour. Res. 18, 325–340 and 341–354, doi:10.1029/WR018i002p00325, doi:10.1029/WR018i002p00341 [2].
  Eagleson, P. S. & Segarra, R. I. 1985, Water Resour. Res. 21, 1483–1493, doi:10.1029/WR021i010p01483 [2]. Salvucci, G. D. &
  Eagleson, P. S. 1992, *A test of ecological optimality for semiarid vegetation*, MIT R. M. Parsons Laboratory Report 335,
  https://hdl.handle.net/1721.1/143080 [S]. Hatton, T. J., Salvucci, G. D. & Wu, H. I. 1997, Funct. Ecol. 11, 665–674 [2, unread].
- LPJmL source, https://github.com/PIK-LPJmL/LPJmL (`src/tree/fpc_tree.c`, `src/tree/establishment_tree.c`,
  `par/lpjparam.cjson`, `par/pft.cjson`) [S code]. Sitch, S. et al. 2003, Glob. Change Biol. 9, 161–185,
  doi:10.1046/j.1365-2486.2003.00569.x [2].
- BIOME4 source, https://github.com/jedokaplan/BIOME4 (`biome4.f`) [S code]. Haxeltine, A. & Prentice, I. C. 1996, Glob.
  Biogeochem. Cycles 10, 693–709, doi:10.1029/96GB02344 [2].
- Cai, W. et al. 2025, Commun. Earth Environ. 6, 19 [S as built in `substance::fapar_max`].
- Wang-Erlandsson, L. et al. 2016, *Global root zone storage capacity from satellite-based evaporation*, Hydrol. Earth Syst. Sci.
  20, 1459–1481, doi:10.5194/hess-20-1459-2016 [S]. Gao, H. et al. 2014, Geophys. Res. Lett. 41, 7916–7923,
  doi:10.1002/2014GL061668 [2].
- Jackson, R. B. et al. 1996, Oecologia 108, 389–411, doi:10.1007/BF00333714 [2; values via LPJmL S]. Rempe, D. M. & Dietrich,
  W. E. 2018, PNAS 115, 2664–2669, doi:10.1073/pnas.1800141115 [2]. Schenk, H. J. & Jackson, R. B. 2002, J. Ecol. 90, 480–494 [2].
  Fan, Y. et al. 2017, PNAS 114, 10572–10577, doi:10.1073/pnas.1712381114 [2].
- Klausmeier, C. A. 1999, *Regular and irregular patterns in semiarid vegetation*, Science 284, 1826–1828,
  doi:10.1126/science.284.5421.1826 [S]. HilleRisLambers, R. et al. 2001, Ecology 82, 50–61,
  doi:10.1890/0012-9658(2001)082[0050:VPFISA]2.0.CO;2 [S, abstract; https://edepot.wur.nl/18959]. Rietkerk, M. et al. 2002,
  Am. Nat. 160, 524–530, doi:10.1086/342078 [2]. Rietkerk, M. et al. 2004, *Self-organized patchiness and catastrophic shifts in
  ecosystems*, Science 305, 1926–1929, doi:10.1126/science.1101867 [S]. Deblauwe, V. et al. 2008, Glob. Ecol. Biogeogr. 17,
  715–723, doi:10.1111/j.1466-8238.2008.00413.x [2].
- Scanlon, T. M., Caylor, K. K., Levin, S. A. & Rodriguez-Iturbe, I. 2007, Nature 449, 209–212, doi:10.1038/nature06060 [2].
  Kéfi, S. et al. 2007, Nature 449, 213–217, doi:10.1038/nature06111 [2]. Caylor, K. K., Scanlon, T. M. & Rodriguez-Iturbe, I.
  2004, Geophys. Res. Lett. 31, L13502, doi:10.1029/2004GL020260 [2].
- Gastner, M. T., Oborny, B., Zimmermann, D. K. & Pruessner, G. 2009, *Transition from connected to fragmented vegetation across
  an environmental gradient: scaling laws in ecotone geometry*, Am. Nat. 174, E23–E39, doi:10.1086/599292 [S,
  https://wrap.warwick.ac.uk/2196/]. Juhász, R. & Oborny, B. 2019, *Percolation theory suggests some general features in range
  margins across environmental gradients*, arXiv:1909.00585 [S]. Sapoval, B., Rosso, M. & Gouyet, J. F. 1985, J. Physique Lett.
  46, L149–L156 [2]. Mertens, S. & Moore, C. 2012, Phys. Rev. E 86, 061109, doi:10.1103/PhysRevE.86.061109 [2].
- Saravia, L. A. et al. 2018, *Power laws and critical fragmentation in global forests*, Sci. Rep. 8, 17766 [S,
  https://pmc.ncbi.nlm.nih.gov/articles/PMC6288094]. Taubert, F. et al. 2018, Nature 554, 519–522, doi:10.1038/nature25508 [2].
- Harsch, M. A. & Bader, M. Y. 2011, Glob. Ecol. Biogeogr. 20, 582–596, doi:10.1111/j.1466-8238.2010.00622.x [2]. Bader, M. Y. et
  al. 2021, Ecography 44, 265–292, doi:10.1111/ecog.05285 [2]. Körner, C. 2012, *Alpine Treelines*, Springer [2].
- Thonicke, K. et al. 2001, Glob. Ecol. Biogeogr. 10, 661–677 [2]. Clark, J. S. et al. 1999, Ecology 80, 1475–1494 [2, unread].
