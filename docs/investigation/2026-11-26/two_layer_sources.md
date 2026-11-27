# The water split between trees and grass: Walter's two layers by law — sources (2026-11-26)

Read-only study for ruling B294. No code was changed, built or run; the illustrations in §3.5 are arithmetic in a scratch
script outside the repository (the game's own bucket stepping and Turc–Pike law, re-typed). Read against
`crates/terrain/src/substance/ecotone.rs` (`bucket_alpha`, `root_zone_mm`, `green_at`, `cell_depth_m`),
`crates/terrain/src/substance.rs` (`fapar_max`, `cover`, `kept_types`, `bucket_flows`, `recharge`, `soil_wetness`),
`crates/terrain/src/forest.rs` (the stand), the B293 bench in `crates/client/src/ecotone.rs` (`Mode::Canopy`,
`Field::canopy_parts`, `runon_cells`), and the previous study `docs/investigation/2026-11-26/canopy_cover_sources.md`
(cited as **CC**, not repeated: Sankaran 2005, Staver/Hirota/Scheffer/Abis, Hogg's CMI, Eagleson's `M₀`, LPJ's FPC, BIOME4's
LAI classes, Wang-Erlandsson's root zone, gradient percolation).

**Marks.** [S] read at source here (the paper's own text, a model's own code). [2] second-hand (an abstract, a later paper, a
repository record; "unread" where only a citation stands behind it). [M] our modelling: an inference, a composition, or
arithmetic done here. Code read at source is licensed GPL/AGPL (MAPSS via MC2, BIOME4, LPJmL): READ ONLY — the equations are
re-derived here, nothing is to be copied.

**Finding in one paragraph.** (1) Walter's hypothesis, as Walter stated it, is a rule for DRY savannas (100–600 mm, level,
fine sandy soil): the grasses are the superior competitors for the topsoil's water and "determine how much water is left over
for the woody plants"; trees live on the water that passes below the grass roots; up to ~250 mm grass alone, above it woody
density rises with rain, above ~500 mm woody plants dominate (Ward, Wiegand & Getzin 2013, read at source). In moist savannas
the split is not water's but disturbance's (fire) and LIGHT's — the limiting resource shifts from soil water to understory light
as rain rises (Beckage et al. 2020). (2) Every model that implements it (Walker et al. 1981; MAPSS, Neilson 1995; BIOME3/4;
LPJ) uses the same three parts: the rain fills the topsoil first and the excess percolates; the grasses draw only the topsoil,
the trees the topsoil and the deep layer; the trees overtop the grass for light. MAPSS does it as a STEADY STATE of the mean
year, per place — the form the game needs. (3) Read in the game's own greenness law (Cai et al. 2025: the water-limited
green share transpires a fixed share of the year's rain, and the P model makes transpiration proportional to fAPAR), the
split needs NO new envelope: Cai's whole green share `G` stays exactly as built, and the two-layer law only decides WHICH
FORM holds it — the trees' share is the larger of (a) the deep layer's share of the transpiration and (b) the share of the
water the light-limited grass in the open cannot use. Both terms are continuous and meet where they are equal, so no line
forms. (4) The deciding reading on the home planet is NOT the soil — it is how far each place's water exceeds the light's need
(`W/L`): where `W ≤ L` (water-limited) the trees hold only the deep layer's share (0–25 % of the green on the illustrations),
so grass dominates; where `W` passes `L` the trees close the canopy as `W/L` grows (closed, ≥ 0.68, from `W/L ≈ 1.8`) — the
fire-free world B293 already stated. (5) Walter's pure two layers need the rain's STORMS to reach the deep layer in summer-rain
climates; the game holds only seasonal totals, so the seasonal cascade reads such places as pure grass — a registered gap with a
closed form ready (Porporato et al. 2004) once an event depth is held.

---

## 1. The question and what the game has

**The ruling (B294).** Cai's green share is the WHOLE green cover; read as crowns (B293's bench) it closed the canopy at
0.82–0.85 wherever water is ample and gave closed forest on 51.3 % of the land, open woodland 48.3 %, open land 0.43 % (today's
node rule 17.8 % forest). Research Walter's two layers at source and bench them: the grasses drink the topsoil, the trees the
deeper root zone, each layer's cover from its own water — grasslands where only the topsoil is wet, patches thickening into
forest where the deep water holds.

**What the game holds, per place, today** [S code]:
- **The seasons**: `Place::rain_share`, `Place::pet_share` (the record's seasons, read over the four 2° climate cells — no
  cell edge), each season's air `anomaly_k` (frozen seasons hold their snow, released at the thaw), the demand at the place's
  own air and pressure (`PetLaw::seasons`, Priestley–Taylor's share `Δ/(Δ+γ)`).
- **The year's water**: the node's rain and PET (the rows); the actual evaporation by Turc–Pike
  (`climate::runoff_mm_yr`: `AET = P/√(1 + (P/PET)²)`).
- **The topsoil**: each 16 m cell's regolith depth (`ecotone::cell_depth_m`: nought on bare rock, the gathered depth in a hollow,
  else the steady soil law's, Oregon Coast Range constants) × 0.15 m/m (`BUCKET_WATER_PER_M`, Manabe after Palmer).
- **The bucket**: Manabe's plain bucket (`bucket_alpha` / `bucket_flows`: evaporation at `PET·min(1, θ/0.75)`, no drainage until
  full, the excess PASSED ON — `bucket_flows` returns each season's passed water; `CoverClimate::recharge` already turns it into
  B221's recharge), stepped by backward Euler until the year repeats — a periodic steady state, no history.
- **The trees' root zone**: `ecotone::root_zone_mm` (B293 step 1; Wang-Erlandsson et al. 2016 — the dry season's largest deficit,
  Gumbel at the kinds' named return periods 2 / 20 / 60 yr).
- **The run-on**: B293's bench adds `runoff × (upslope cells − 1)` by Quinn's multiple-flow area (`runon_cells`); B221's steady
  wetness (`soil_wetness`, O'Loughlin) marks the saturated cells.
- **The green share**: `fapar_max` = the smooth minimum of Cai's water limit `W = f0·P·cₐ(1−χ)/(1.6·D·A₀)` and light limit
  `L = 1 − z/(k·A₀)`; `green_at` evaluates it at a place's own air. Both limits are computed separately inside `fapar_max` today
  and only their smooth minimum `G` is returned.
- **The cold**: TREELIM at the place's air with the years' spread (B241), B293's `cold_share`.

---

## 2. The laws

### 2.1 Walter's hypothesis as Walter stated it — Ward, Wiegand & Getzin 2013 [S, PMC full text]

- **Statement.** Walter (1939; 1971; 1973) contrasted the WATER ECONOMY of grasses and woody plants: grasses (his were C4) transpire
  intensively until dormancy; woody plants regulate their stomata more finely. Transpiration differences are the ultimate cause, the
  roots the proximate one. Quoted (Walter 1973b): *"But it is still the grasses which are the dominating partner, and they determine
  how much water is left over for the woody plants."* The "grass roots in topsoil, tree roots in subsoil" version is Walker &
  Noy-Meir's 1982 reduction (§2.2), the term "two-layer hypothesis" Walker et al. 1981's.
- **Domain.** Natural dry savannas, level topography, "average, fine-textured sandy soils", 100–600 mm a year. Walter EXCLUDED
  edaphic savannas (stony, two-layered or nutrient-poor soils) and anthropogenic ones (fire, grazing, waterlogging).
- **Numbers (a reading, not a calibration).** Up to ~250 mm grasses dominate almost exclusively and tree seedlings cannot
  establish; above 250 mm woody density rises with rain "because some water penetrates into the subsoil"; up to ~500 mm grasses are
  functionally dominant and trees tolerated; above ~500 mm woody plants dominate.
- **Evidence** (36 studies): 25 support, 4 partial, 7 against. Dry savannas 7 of 8 support; temperate drylands 14 of 15 (e.g.
  Patagonia: grass roots dominate the top 15 cm, shrub roots below 35 cm; Colorado shortgrass: grasses ~50 % of roots in the top 30
  cm, shrubs more below 50 cm; Chihuahuan Desert: 15 mm of rain raised the grass's water potential, not the shrub's). Moist savannas
  (> 650 mm) 4 of 13 support — "The two-layer hypothesis was never proposed for moist savannas"; there codominance is "primarily
  mediated by disturbance". Coarse soils favour deeper-rooted trees, fine soils shallow grasses (Ward & Esler 2011; Nano & Clarke
  2010); topography can reverse the ratio (Wu & Archer 2005). Winter rain (deep recharge) favours woody plants; the summer share
  favours grasses (Ehleringer et al. 1991; Schwinning et al. 2005) — the authors extend the hypothesis to dry areas "regardless of
  rainfall season", more likely with biannual rain. Knoop & Walker 1985's "superior competitor": one form more efficient at the
  topsoil's water, no complete root separation needed.
- **Determinism.** A qualitative rule; deterministic once its parts are laws (§3).
- **Home planet** [M]: land rain 423 mm at the median, 279–591 mm between the 10th and 90th percentiles — inside Walter's
  domain everywhere but the wettest decile; a 55° tilt puts rain and demand in different seasons (B148) — the WINTER-RAIN case,
  where the woody plants' deep recharge is strongest.

### 2.2 Walker, Ludwig, Holling & Peterman 1981; Walker & Noy-Meir 1982 [2, abstracts and citations]

- **Model.** Grass and woody biomass compete for the water of the soil's SURFACE layers; woody plants alone reach a deep source.
  Percolation to the deep layer falls as the grass draws the topsoil down, so grazing (less grass) lets water past to the trees —
  bush encroachment. Two stable states; their persistence under ranching depends on periodic heavy grazing. Walker & Noy-Meir's
  "minimum model for a savanna": competition only in the upper layer, where water stands briefly before it evaporates.
- **Equations** unread (J. Ecol. 69: 473–498; the chapter in *Ecology of Tropical Savannas*, Springer 1982); no open restatement
  found. **Determinism**: an ODE system with history (two stable states) — not a per-place function.

### 2.3 Eagleson & Segarra 1985 [2, abstract]

- Trees and grass compete for water AND light; Eagleson's ecological optimality fixes both canopy densities and both plant
  coefficients at equilibrium. One tree–grass equilibrium, matching savannas in Sudan and the Transvaal, stable to density
  perturbations, metastable to climate; the two monocultures (grassland, forest) unstable. Needs storm statistics and soil hydraulics
  the game does not hold (CC §2.4). Hypothesis 2 of the parent theory has no root (CC §2.4) — read with care.

### 2.4 MAPSS (Neilson 1995) — the steady-state two-layer biogeography [S: the ORNL archive guide; S code: MAPSS's routines as ported in MC2, `src/MAPSSfcns.cpp`, `src/MAPSSbiogeographyModel.cpp`, GPL-3.0, read only]

- **Frame** [S guide]: "The model calculates the leaf area index of both woody and grass life forms … in competition for both light
  and water, while maintaining a site water balance consistent with observed runoff. Water in the surface soil layer is apportioned to
  the two life forms in relation to their relative LAIs and stomatal conductance, i.e. canopy conductance, while woody vegetation
  alone has access to deeper soil water." It runs on the MEAN climate (twelve months) to an annual equilibrium — a steady state per
  place, no history. Three layers: surface 0–0.5 m, intermediate 0.5–1.5 m, deep below 1.5 m (the `site` file).
- **The water's order** [S code, `infiltrate`]: each month's infiltration fills the surface layer to its capacity, the excess the
  intermediate, then the deep (top-down); saturated and unsaturated drainage passes on between layers; the deep layer feeds base flow.
  Interception `3 mm × (1 − e^(−LAI_total))` per rain event.
- **Transpiration** [S code, `TranspireStep`]: each form's potential `T_v = PET′·(1 − e^(−k_v·LAI_v·g_v/g_max,v))` (`PET′` the PET less
  interception); the SURFACE layer's available water is split by the forms' potential water use `LAI_v·g_v/g_max,v` over their sum;
  the grass then takes any surface water left; the woody form takes its unmet demand from the INTERMEDIATE layer. Stomatal
  conductance falls with PET and the soil's water potential (Denmead & Shaw 1962).
- **The leaf area** [S code]: the woody LAI is reduced in proportion to the growing season's deficit (`ΔLAI = deficit/(ΣT/LAI)`, i.e.
  LAI ∝ transpiration) and raised while the driest growing month keeps a reserve over a threshold, until the year repeats — "soil
  water is just utilized during the growing season". The grass LAI inverts the transpiration law,
  `LAI_g = −g_max·ln(1 − T_g/PET′)/(g·k)`, capped by its LIGHT ceiling, which falls linearly with the woody LAI from the grass's own
  bound at woody LAI 0 to nought at woody LAI 5 (`LightAttenuate`; `full_attenuation_lai` 5.0).
- **Constants** [S code]: energy bounds on LAI — grass 6, tree 15, shrub 3.5; `k_transp` grass 4.0 against trees 1.5–2.95 by zone
  and leaf; classification — forest where tree LAI ≥ 3.75, tree savanna ≥ 1.85 (0.65 in the tropical zone). The archive note:
  "for each unique climate data set … the set of parameter files were modified slightly" — the parameters are CALIBRATED to
  runoff, not laws. As crown share with `k = 0.5` [M]: LAI 3.75 → 0.85, 1.85 → 0.60, 0.65 → 0.28.
- **Determinism.** Deterministic, monthly, iterated to equilibrium. **What the game takes**: the order of the water (top-down,
  the excess passes on), the deep layer woody-only, the grass's light ceiling falling with the trees — not its calibrated
  conductance tables.

### 2.5 BIOME3 / BIOME4 (Haxeltine & Prentice 1996; Kaplan) [S code, `biome4.f`, GPL-2, read only]

- **Two layers**: top 300 mm and bottom 1 200 mm of a 1.5 m soil, each `whc × depth` (whc 0.10–0.15 by FAO texture, 0.30 organic).
- **Daily balance**: `w₁ += (P + melt − perc − r₁·AET)/W₁`, `w₂ += (perc − r₂·AET)/W₂`; percolation `perc = k₁·w₁⁴` mm/day (`k₁` 3–5 by
  texture: it drains BEFORE the top layer is full); the extraction split `r₁ = root·w₁/wr`, `r₂ = (1 − root)·w₂/wr` with
  `wr = root·w₁ + (1 − root)·w₂`; supply `Emax·wr`; demand by Monteith's `α = min(1, 1.4·(1 − e^(−g/5)))`; overflow of either
  layer is runoff/drainage.
- **Root share in the top 30 cm** ("from Jackson et al."): tropical evergreen 0.69, tropical raingreen 0.70, temperate broadleaved
  evergreen 0.67, temperate deciduous 0.65, cool conifer 0.52, boreal evergreen and deciduous 0.83, temperate grass 0.83, tropical
  grass 0.57, woody desert 0.53, tundra shrub and cold herbs 0.93.
- **Trees vs grass**: each PFT is solved ALONE at its NPP-optimal LAI (no shared water); the mixed classes take
  `treepct = (8/5)·NPP_wood/NPP_grass − 0.54`, clamped to [0, 1] (an empirical rule with a clamp — refused as a law here, B23).
- **What the game takes**: Jackson's root shares as a reading; the drainage law `k₁·w⁴` as the alternative to the plain bucket
  (§4 item 5).

### 2.6 LPJ / LPJmL [S code, `src/lpj/water_stressed.c`, `src/grass/fpc_grass.c`, `src/grass/establishment_grass.c`, `src/grass/light_grass.c`, AGPL-3, read only; Sitch et al. 2003, Gerten et al. 2004 [2]]

- **Uptake by layer**: each PFT's relative water `wr = Σ_l rootdist_l·w_l` (Jackson's β profiles, CC §2.6); supply
  `Emax·wr·phen`, the PFT's share `supply·FPC`; demand from the canopy conductance (Monteith's form, `α_m`, `g_m`); the
  transpiration taken from each layer in proportion to `rootdist_l·w_l`. Grasses and trees draw the SAME layers by their root shares
  — no exclusive layer.
- **Light**: trees first; grass establishes only on the ground the trees leave (`est = (1 − FPC_total)/n_est`), and the grasses'
  FPC is cut back to the permitted maximum (`light_grass`). FPC `= 1 − e^(−k·LAI)` per PFT.
- **Determinism**: a stepped history (carbon allocation, establishment, mortality) — not a per-place function. **What the game
  takes**: the trees-overtop-grass light rule (`grass ≤ 1 − FPC_tree`).

### 2.7 Root profiles [S Jackson 1996; 2 others]

- **Jackson et al. 1996** [S, PDF text]: `Y = 1 − β^d` (d in cm, Y the cumulative root share). By functional group: **grasses β 0.952
  (44 % of roots in the top 10 cm), shrubs 0.978 (21 %), all temperate and tropical trees 0.970 (26 % in the top 10 cm, 60 % in the
  top 30 cm)**; the global mean 0.966. By biome: temperate grassland 0.943 (83 % in the top 30 cm, root biomass 1.4 kg/m²), boreal
  forest 0.943, temperate coniferous 0.976 (52 %, 4.4 kg/m²), temperate deciduous 0.966, tropical evergreen 0.962, tropical
  grassland/savanna 0.972, desert 0.975, sclerophyllous shrubs 0.964, tundra 0.914. [M arithmetic]: the grasses hold 95 % of their
  roots within `ln 0.05/ln 0.952 = 61 cm` (90 % within 47 cm); the trees within 98 cm.
- **Schenk & Jackson 2002 (J. Ecol.)** [2, abstract]: absolute rooting depths fall with aridity while RELATIVE depths rise; root system
  size annuals < forbs = grasses < semi-shrubs < shrubs < trees; "rooting depths increase if water is available at depth and if there
  is transpirational demand for it". **Schenk 2008** [2]: the shallowest possible extraction profile (water taken top-down, roots in
  proportion to the long-term uptake at each depth) predicts measured profiles better than biome means. **Laio, D'Odorico & Ridolfi
  2006** [2]: an analytical root profile from the rain pulses' timing and size; deepest where PET slightly exceeds rain, deeper in
  coarse soils.

### 2.8 Holdo 2013 — rooting niches under stochastic rain [S, PMC full text; equations are images, read from the text]

- **Model.** 70 cm of soil in 8 layers; each layer's relative saturation gains infiltration, loses percolation (`K_sat`, τ), top-layer
  evaporation and the profiles' transpiration (Michaelis–Menten in root mass, linear stress below `S*` to the wilting point,
  rescaled to `T_atm`); biomass grows by `WUE × T − RESP·B`. Rain: Poisson arrivals, lognormal depths, fitted to four LTER sites.
  Four Beta root profiles: super-shallow (0.1, 1) and shallow (0.5, 5) "grassy", intermediate (0.5, 1) and deep (1, 1) "tree-like".
  Parameters from Nylsvlei and published hydrology (coarse soil: `S_f` 0.30, `S_w` 0.05, `S*` 0.10, `K_sat` 1 100 mm/d; fine: 0.50,
  0.10, 0.20, 300 mm/d; `T_atm` 3.25 mm/d, WUE 4 g/kg); "no parameter tuning or fitting".
- **Results.** At 650 mm and coarse soil the shallow and intermediate profiles persist, the deep one declines; with DETERMINISTIC rain
  (MAP/365 each day) the super-shallow profile excludes every other within 100 years — "rainfall stochasticity is a key ingredient";
  along 300–1 500 mm the shallow profile peaks near 600 mm, the intermediate near 1 200 mm, the deep keeps rising past 1 200 mm;
  fine soils favour shallow profiles; shallow strategies dominate the dry end, deep the wet end.
- **Determinism.** Stochastic daily simulation with history — not per place; its LESSON is binding for the game's form: a mean-rain
  bucket cannot pass water below the grass roots in a season whose total does not fill the topsoil (§5 gap 2).

### 2.9 The rain's intensity and the water below the topsoil

- **Kulmatiski & Beard 2013** [2, abstract and the university's summary]: rainout shelters in Kruger National Park; with the year's
  total unchanged, fewer and larger events cut the water flux at 0–10 cm, raised it at 20+ cm, increased woody growth and decreased
  grass growth. Berry & Kulmatiski 2017 [2]: small intensity increases give large increases of deep (20–130 cm) water.
- **Porporato, Daly & Rodriguez-Iturbe 2004** [2: the closed form as restated by Yin & Porporato 2026, arXiv:2609.25533, read at
  source; the original unread]: a bucket of storage `w₀` under Poisson rain (rate λ, mean event depth α, exponential depths) with
  evaporation linear in the fill up to `E_max`; at statistical steady state
  `E/P = 1 − D_I·γ^(γ/D_I − 1)·e^(−γ) / [Γ(γ/D_I) − Γ(γ/D_I, γ)]`, `D_I = E_max/(αλ)` (the dryness index), `γ = w₀/α` (the storage
  index); "Rainfall exceeding the available soil-water storage contributes to runoff and deep drainage" — so `1 − E/P` is the share
  of the rain that passes the topsoil. Closed form, deterministic, per place; needs α (not held).
- **Home planet** [M arithmetic, the formula above]: a grass topsoil of 90 mm and events of 10 mm (γ 9) pass 24 % of the rain at
  `D_I` 1.0, 17 % at 1.2, 5.5 % at 1.9; a thin 22.5 mm topsoil (γ 2.25) passes 44 / 39 / 29 %; events of 20 mm on 90 mm pass 33 / 27 /
  15 %. The seasonal mean bucket passes NOTHING in any season whose rain does not fill the topsoil.

### 2.10 Stochastic and spatial tree–grass models [2, abstracts]

- **D'Onofrio et al. 2015**: soil moisture + tree life stages; grassland → savanna → forest along mean rain, grasses outcompeting
  seedlings; intermittent rain lets trees and grass coexist at LOWER mean rain than steady rain.
- **Yu & D'Odorico 2014**: woody plants suppress grass production with lateral roots, water and light limits, without grazers; the
  grass–fire feedback makes bistability over a wide rain range.
- **van Wijk & Rodriguez-Iturbe 2002** (WRR 38(9) 1179): a cellular automaton on ecohydrological dynamics; **Caylor, D'Odorico &
  Rodriguez-Iturbe 2006** (WRR 42 W07424): along the Kalahari transect the observed structure sits at the minimum of water stress /
  maximum of water use, the optimal lateral root extent falling with rain. **Sankaran, Ratnam & Hanan 2004** (Ecol. Lett. 7, 480–490):
  competition-based (niche) and demographic-bottleneck (fire, drought, browsing) explanations reviewed.
- **Determinism.** All dynamic or stochastic simulations; none a closed per-place function. Their shared statement: rain intermittency
  and the soil's texture set how much water passes the grass; fire decides the mesic states.

### 2.11 The game's greenness law read as transpiration — Cai et al. 2025 [S, PDF text]

- The water-limited fAPAR is "a water-limited value transpiring a constant fraction of annual precipitation": with `A = fAPAR·A₀`
  (GPP), `E = 1.6·G_s·D` and `E = f₀·P`, rearranged `fAPAR_w = f₀·P·cₐ(1 − χ)/(1.6·D·A₀)`. "Plants collectively adjust their rooting
  behaviour to extract a fraction of annual precipitation from the soil, regardless of its distribution through the year, and allocate
  carbon to leaves in such a way that all of this water is transpired." `f₀` is the transpiration/precipitation ratio (Good et al.
  2015 [2]: unimodal in the aridity index, ~0.6 at its peak near `PET/P ≈ 1.5`, falling with aridity; Cai keep it constant, fitted
  0.62). The P model makes fAPAR, GPP and transpiration proportional (Stocker et al. 2020; Tan et al. 2021 [2]).
- **What follows** [M]: at one place's air both forms share `D`, `cₐ`, `A₀` (and `χ` while the grass is C3, §5 gap 3), so each form's
  fAPAR is its transpiration over the same water cost: `c_v = T_v/κ`, `κ = 1.6·D·A₀/(cₐ(1 − χ))`. Splitting `T = f₀·P` between the
  forms splits Cai's green share in the same ratio, and the calibrated total is untouched.

### 2.12 The shift from water to light; the readings

- **Beckage et al. 2020** [S, chapter text]: "We expect a shift in the limiting resources from soil water to understory light with
  increasing precipitation. At low precipitation, water limitations will prevent trees from forming an overstory canopy"; at higher
  rain fire (and its feedbacks) keeps savannas open — absent fire, the closed canopy excludes the grass by light.
- **Readings for the bench** (CC §2.1, §2.3): Sankaran's 99th-quantile bound `0.14·MAP − 14.2` % to closure at 650 ± 134 mm (run-on
  sites excluded); Hogg's forest at `P − PET > 0`, aspen parkland ("patches of trembling aspen interspersed with grassland") to
  −150 mm, grassland below, "trees absent except along water-courses"; Walter's 250 / 500 mm (§2.1).

---

## 3. Recommendation — the per-place composition

### 3.1 The two layers' capacities [S laws + M composition]

- **The topsoil (the grasses' layer)**: `W₁ = 0.15 m/m × min(z(x), z_g)` mm — `z(x)` the cell's regolith (`cell_depth_m`), `z_g` the
  grasses' rooting depth by Jackson 1996's functional-group profile (β 0.952: 61 cm holds 95 % of the roots, a NAMED Earth
  calibration). On a thin crest the topsoil is the regolith; on a deep plain it is the grass's root depth.
- **The deep layer (the trees' alone)**: `W₂ = max(0, S_R,L − W₁)` — the root zone the climate sizes for the trees
  (`root_zone_mm` at the kind's return period, B293 step 1) less what the grass layer holds: the trees' roots below the grass,
  in deeper soil or weathered rock (Rempe & Dietrich 2018; Fan et al. 2017 [2]).

### 3.2 The order of filling — a two-bucket cascade, the game's own stepping [S laws + M composition]

For each thawed season `s` (frozen seasons hold their snow, released into the first thawed season, as `bucket_alpha`):
1. **Into the topsoil**: the season's rain `P_s = (P + R)·r_s` (`R` the run-on, B293's, spread by the rain's shares — [M]) plus
   the released snow.
2. **The topsoil's evaporation**: `ET₁,s = PET_s·min(1, θ₁/0.75)` (Manabe's plain bucket, `bucket_alpha`'s step); when full, the
   excess PASSES ON (`bucket_flows`' passed water) — MAPSS's top-down `infiltrate`.
3. **The deep layer**: its input is the topsoil's passed water; its evaporation `ET₂,s = (PET_s − ET₁,s)·min(1, θ₂/0.75)` (the demand
   the topsoil did not meet — [M]); its excess drains (B221's recharge).
4. **The periodic year**: stepped until the year repeats (the existing `BUCKET_YEARS` / `BUCKET_REPEAT` stop) — no history.
5. **Out**: `E₁ = Σ ET₁,s`, `E₂ = Σ ET₂,s`, the deep share `φ₂ = E₂/(E₁ + E₂)`.

A cell B221 marks saturated in a season holds its deep layer full that season (the water table — Fan et al. 2017; Hogg's trees along
watercourses; Sankaran's excluded run-on sites) — [M], benched as a switch.

### 3.3 Each layer's cover — Cai's green share split by the two laws [S laws + M composition]

With Cai's `W` (water limit) and `L` (light limit) at the place's air under `P + R`, and `G` their smooth minimum (all as built in
`fapar_max`, which must return `W` and `L` beside `G`):

```
s_t = max( φ₂ ,  (W − L)/(W − G·L) )        (the second term counts only where W > L; the two meet where they are equal)
c_t = s_t · G · χ_cold                        (χ_cold: TREELIM's share of the years at the place's air, B293's cold_share)
c_g = G − c_t                                 (the grasses' and forbs' green, over the whole place)
g_open = c_g / (1 − c_t)                      (the grass's density on the open ground between the crowns)
```
both under Liebig's soil-mantled share (as today). The two terms are the two regimes of §2.12:
- **(a) Water-limited — Walter's layers.** The grass is the superior competitor in the topsoil (Walter's "the grasses … determine
  how much water is left over"; Knoop & Walker's superior competitor; Jackson's grasses 44 % of roots in the top 10 cm against the
  trees' 26 %), so in equilibrium it takes the topsoil's water; the trees transpire the deep layer's (Walker et al. 1981; MAPSS).
  By §2.11 the cover follows the transpiration: `c_t = G·φ₂`. Holds while the grass in the open can use all the topsoil's water,
  `(1 − φ₂)·W ≤ L·(1 − c_t)`.
- **(b) Energy-limited — light.** Where the topsoil gives more than the grass on the open ground can transpire at its light limit
  (`κ·L·(1 − c_t)`; the trees overtop: LPJ's `grass ≤ 1 − FPC_tree`, MAPSS's light ceiling), the trees take the rest:
  `c_t = G·(T − κL(1 − c_t))/T`, solved `c_t = G·(W − L)/(W − G·L)` — 0 at `W = L`, → `G` as `W/L` grows. This is the fire-free
  world B293 stated (Bond et al. 2005; Sankaran's "would switch to a wooded state").
- **Why not MAPSS's own split.** Sharing the topsoil in proportion to the forms' demand (MAPSS's `LAI·g` weights) is DEGENERATE under
  one water cost `κ`: any deep water then gives the trees all of `G`, and without deep water every split is an equilibrium. MAPSS
  escapes only through its calibrated conductance tables (grass `k_transp` 4.0 against the trees' 1.5–2.95). The superior-competitor
  form is the published resolution that needs no calibrated table [M].

### 3.4 How the split lays out patches and closed cores [M]

`s_t` varies at each 16 m point through three held fields, continuously (no threshold anywhere):
1. **The topsoil's thickness** (`z(x)`): a thin regolith passes more water below the grass — trees on thin-soil crests and rock-floored
   ground, grass on deep-soil plains (Walter's excluded "stony" savannas; coarse/stony soils favour trees, Ward & Esler 2011). Matters
   only where water limits (term a).
2. **The run-on** (`R`): a hollow's extra water raises `W` and the cascade's percolation together — groves along the drainage lines,
   thickening down the hollows (Hogg's watercourses, Sankaran's excluded run-on sites, Caylor's flow-path organisation).
3. **The air** (`χ_cold`, the demand by height): the treeline's patches as B241/B291 drew them.

At a climate margin `W/L` passes through ~1 and `φ₂` is small, so `s_t` follows (1)–(2): patches on the crests and in the hollows,
grass between. Inside the wet core `W/L ≫ 1`, `s_t → 1` and the canopy closes. The trees' points re-tiled at `c_t(x)` (B293 as built)
then give the gradient-percolation edge (CC §2.8): lone crowns and clumps below `φ_c ≈ 0.68`, a connected canopy above it, a fractal
hull between — never a drawn line. The floor (litter under `c_t`, the grass's textures on the open ground at `g_open`) is one field
with the trees.

### 3.5 What it gives — illustrations [M arithmetic; four seasons; L = 0.83; not the planet's census]

The cascade (§3.2, the game's stepping re-typed; `S_R` the mean year's deficit, no Gumbel):

| P / PET (mm) | seasons | topsoil z | W₁ / W₂ (mm) | E₁ / E₂ / drained (mm) | φ₂ |
|---|---|---|---|---|---|
| 280 / 600 | rain in the cool half (the tilt's case) | 0.15 m | 22 / 85 | 244 / 36 / 0 | 0.13 |
| 280 / 600 | same | 0.6 m | 90 / 18 | 280 / 0 / 0 | 0.00 |
| 280 / 600 | rain with the demand, or even | any | 22–92 / 0 | 280 / 0 / 0 | 0.00 |
| 423 / 500 | rain in the cool half | 0.15 m | 22 / 98 | 270 / 92 / 61 | 0.25 |
| 423 / 500 | same | 0.6 m | 90 / 30 | 312 / 32 / 78 | 0.09 |
| 423 / 500 | rain with the demand, or even | any | — / 0 | 423 / 0 / 0 | 0.00 |
| 423 / 500 + run-on of 4 upslope cells (823) | cool half | 0.6 m | 90 / 30 | 386 / 30 / 407 | 0.07 |
| 600 / 450 | cool half | 0.6 m | 90 / 12 | 327 / 12 / 261 | 0.04 |

The split (§3.3) on those deep shares, by the place's `W/L` (water to light):

| `W/L` | φ₂ = 0 | φ₂ = 0.09 | φ₂ = 0.25 | regime |
|---|---|---|---|---|
| 0.4 | trees 0, grass 0.33 | 0.03 / 0.30 | 0.08 / 0.25 | water-limited: grass, trees on the crests |
| 0.8 | 0 / 0.65 | 0.06 / 0.59 | 0.16 / 0.48 | savanna; open woodland on thin soil |
| 1.2 | 0.42 / 0.39 | 0.42 / 0.39 | 0.42 / 0.39 | light begins: woodland, trees by the surplus |
| 1.8 | 0.68 / 0.15 | same | same | the crowns connect |
| 3.6 | 0.78 / 0.05 | same | same | closed forest |

Readings [M]: (i) in water-limited land the trees hold only the deep layer's share — grasslands on summer-rain and even-rain plains,
savanna and woodland where the tilt's cool-season rain recharges the deep layer, more trees on thin soil and in hollows; (ii) in
energy-limited land the deep layer no longer matters and the canopy closes as `W/L` grows past ~1.8. **So the planet's forest extent
under this law is decided by the distribution of `W/L` over its land** — the first number the bench must read. If most land has
`W/L > 1.8`, the planet stays largely forested BY LAW (a fire-free world); the grass's lawful remedy there is the fire law (§5 gap 1),
not more water accounting.

### 3.6 Hosts, determinism, cost

- Every step is a function of held fields (the record's seasons, the rows, the cell's regolith and run-on, the air) in `Gf` — the same
  on both hosts (SL10); no new data crosses.
- The cascade is two `bucket_alpha` steppings per place: tabulate per node like B241's tables (axes: the air `T`, `ln(P + R)`, `W₁`;
  `W₂` from the node's `S_R`), storing `φ₂` beside today's `W`, `L`; points interpolate the table. The run-on planes keep B293's
  bench cost (a bench's price; the game's run-on is its own build question).
- The far rungs fold `c_t` and `c_g` (B227): both are continuous fields, so the means fold without the step shares' loss.

### 3.7 The bench (readings, never targets — B38)

Planet census before/after: the land's `W/L` distribution (share under 1, 1–1.8, over 1.8); `φ₂` over land; the forest
(`c_t ≥ 0.6`), open woodland, savanna, grassland shares against 17.8 % (node rule) / 51.3 % (B293); `c_t` against rain beside
Sankaran's bound; the forest nodes' `P − PET` beside Hogg's 0 / −150 mm; dry summer-rain stands beside Walter's 250 / 500 mm.
Renders (B246) at `core_sheet`, `edge_sheet`, `canopy_sheet` poses at 30 m, 150 m, 1 km, 10 km — the edge, the core, a grassland —
before and after; B233 (no straight runs, no 16 m grid in `c_t`).

---

## 4. What stays a stated choice

1. **The grasses' layer depth**: Jackson 1996's grasses β 0.952 at 95 % of the roots (61 cm) — the share 95 % is ours (MAPSS and LPJ
   use 0.5 m, BIOME4 0.3 m).
2. **Exclusive layers and the grass's priority in the topsoil**: Walter's pure form (Walker & Noy-Meir's reduction). Real roots
   overlap (Jackson: 60 % of tree roots in the top 30 cm; Holdo: coexistence needs stochastic rain); the priority stands in for the
   grasses' superior topsoil competition.
3. **The deep layer's capacity** `S_R,L − W₁` (Wang-Erlandsson's root zone at the kinds' named return periods).
4. **The deep layer's demand** = the season's demand the topsoil did not meet.
5. **No drainage until full** (B221's plain bucket; BIOME4's `k₁·w⁴` and MAPSS's Darcy analogue drain before full — a benched
   alternative).
6. **Cai's total conserved; cover shares follow transpiration shares** (one water cost `κ` for both forms; the grass's light limit is
   Cai's `L`).
7. **Term (b)**, the continuous light regime. Refused alternatives: LPJ's trees-take-all-light at `W > L` (a jump at `W = L`: a line
   wherever `W/L` crosses one, against B291/B233) and the bistable states of Walker et al. 1981 (need a history).
8. **A world without fire** (B293), so term (b) closes mesic grasslands.
9. **The run-on** into the topsoil by the rain's seasons; B221's saturated cells with a full deep layer.

## 5. Open gaps

1. **Fire** — Earth's mesic grasslands and savannas (CC gap 1; Beckage 2020; Ward: moist savannas "primarily mediated by
   disturbance"). Under this law it is the only lawful way grass holds energy-limited land.
2. **Storm-scale percolation** — the seasonal cascade passes no water below the grass in summer-rain and even-rain climates, where Earth's
   storms do (Holdo 2013; Kulmatiski & Beard 2013; Walter's rise above 250 mm). Porporato's closed form (§2.9) adds it per season with
   `γ = W₁/α`, `D_I = PET_s/P_s`, once a mean event depth α is held — by a law, by the weather step's storm list, or as a NAMED Earth
   calibration read at source first (none read here). Until then dry summer-rain land reads as grass alone.
3. **C4 grasses** — Walter's grasses were C4; the P model takes `m = 1` and another `χ` for them (Cai's Methods), a lower water cost
   `κ_g`; the split then generalises to `c_v = T_v/κ_v`.
4. **Soil texture** — every soil reads as loam (B221's interim); sand passes more water below the grass (Sankaran's sandy soils; Ward &
   Esler 2011; Laio 2006).
5. **The forms' water economy** — Walter's stomatal and phenological differences (grass dormancy, woody regulation); hydraulic lift
   (Ludwig et al. 2004 [2]); nutrients; browsing.
6. **Shrubs** as a third form (MAPSS's shrub LAI, BIOME1's sclerophyll and desert shrubs) — today the trees' term only.
7. **Waterlogging** — saturated cells may be treeless wetlands (LPJmL's inundation stress) rather than gallery forest.
8. **Unread at source**: Walker et al. 1981 and Walker & Noy-Meir 1982 (equations), Walter 1971/1973, Eagleson & Segarra 1985, Neilson
   1995 (its Appendix 2), Haxeltine & Prentice 1996, Sitch et al. 2003, Gerten et al. 2004, Knoop & Walker 1985, Porporato et al. 2004
   (original), Kulmatiski & Beard 2013 (full text), Schenk & Jackson 2002, Schenk 2008, Laio et al. 2006, Good et al. 2015, D'Onofrio
   2015, Yu & D'Odorico 2014, van Wijk & Rodriguez-Iturbe 2002, Caylor et al. 2006, Sankaran et al. 2004.

---

## Sources

- Ward, D., Wiegand, K. & Getzin, S. 2013, *Walter's two-layer hypothesis revisited: back to the roots!*, Oecologia 172, 617–630,
  doi:10.1007/s00442-012-2538-y [S, https://pmc.ncbi.nlm.nih.gov/articles/PMC3679411].
- Walker, B. H., Ludwig, D., Holling, C. S. & Peterman, R. M. 1981, *Stability of semi-arid savanna grazing systems*, J. Ecol. 69,
  473–498, doi:10.2307/2259679 [2]. Walker, B. H. & Noy-Meir, I. 1982, *Aspects of the stability and resilience of savanna
  ecosystems*, in Huntley & Walker (eds), Ecology of Tropical Savannas, Springer, doi:10.1007/978-3-642-68786-0_27 [2].
- Eagleson, P. S. & Segarra, R. I. 1985, *Water-limited equilibrium of savanna vegetation systems*, Water Resour. Res. 21, 1483–1493,
  doi:10.1029/WR021i010p01483 [2].
- Neilson, R. P. 1995, *A model for predicting continental-scale vegetation distribution and water balance*, Ecol. Appl. 5, 362–385,
  doi:10.2307/1942028 [2]. Neilson, R. P., Lenihan, J. M., Bachelet, D. & Drapek, R. 2007, *MAPSS: Mapped Atmosphere-Plant-Soil System
  Model, Version 1.0*, ORNL DAAC (archive guide) [S, https://daac.ornl.gov/MODELS/guides/MAPSS_guide.html]. MAPSS's routines in MC2
  (`src/MAPSSfcns.cpp`, `src/MAPSSbiogeographyModel.cpp`), GPL-3.0 [S code, https://github.com/john-b-kim/mc2].
- BIOME4 source (Kaplan; BIOME3 = Haxeltine, A. & Prentice, I. C. 1996, Glob. Biogeochem. Cycles 10, 693–709, doi:10.1029/96GB02344),
  `biome4.f`, GPL-2 [S code, https://github.com/jedokaplan/BIOME4].
- LPJmL source, `src/lpj/water_stressed.c`, `src/grass/fpc_grass.c`, `src/grass/establishment_grass.c`, `src/grass/light_grass.c`,
  AGPL-3 [S code, https://github.com/PIK-LPJmL/LPJmL]. Sitch, S. et al. 2003, Glob. Change Biol. 9, 161–185,
  doi:10.1046/j.1365-2486.2003.00569.x [2]. Gerten, D. et al. 2004, J. Hydrol. 286, 249–270 [2].
- Jackson, R. B., Canadell, J., Ehleringer, J. R., Mooney, H. A., Sala, O. E. & Schulze, E. D. 1996, *A global analysis of root
  distributions for terrestrial biomes*, Oecologia 108, 389–411, doi:10.1007/BF00333714 [S,
  https://jacksonlab.stanford.edu/sites/g/files/sbiybj20871/files/media/file/oecol96c.pdf].
- Schenk, H. J. & Jackson, R. B. 2002, J. Ecol. 90, 480–494 [2]; 2002, Ecol. Monogr. 72, 311–328 [2]. Schenk, H. J. 2008, Vadose Zone J.
  7, 1119–1124, doi:10.2136/vzj2007.0119 [2]. Laio, F., D'Odorico, P. & Ridolfi, L. 2006, Geophys. Res. Lett. 33, L18401,
  doi:10.1029/2006GL027331 [2].
- Holdo, R. M. 2013, *Revisiting the two-layer hypothesis: coexistence of alternative functional rooting strategies in savannas*, PLoS
  ONE 8, e69625, doi:10.1371/journal.pone.0069625 [S, https://pmc.ncbi.nlm.nih.gov/articles/PMC3741314].
- Kulmatiski, A. & Beard, K. H. 2013, *Woody plant encroachment facilitated by increased precipitation intensity*, Nature Clim. Change 3,
  833–837, doi:10.1038/nclimate1904 [2, https://digitalcommons.usu.edu/wild_facpub/2491].
- Porporato, A., Daly, E. & Rodriguez-Iturbe, I. 2004, *Soil water balance and ecosystem response to climate change*, Am. Nat. 164,
  625–632, doi:10.1086/424970 [2]; the closed form as restated in Yin, J. & Porporato, A. 2026, arXiv:2609.25533 [S,
  https://arxiv.org/html/2609.25533].
- D'Onofrio, D., Baudena, M., D'Andrea, F., Rietkerk, M. & Provenzale, A. 2015, Water Resour. Res. 51,
  doi:10.1002/2014WR015515 [2]. Yu, K. & D'Odorico, P. 2014, J. Geophys. Res. Biogeosci. 119, doi:10.1002/2013JG002577 [2].
  van Wijk, M. T. & Rodriguez-Iturbe, I. 2002, Water Resour. Res. 38(9), 1179 [2]. Caylor, K. K., D'Odorico, P. & Rodriguez-Iturbe, I.
  2006, Water Resour. Res. 42, W07424, doi:10.1029/2005WR004683 [2]. Sankaran, M., Ratnam, J. & Hanan, N. P. 2004, Ecol. Lett. 7,
  480–490 [2].
- Cai, W., Zhu, Z., Harrison, S. P., Ryu, Y., Wang, H., Zhou, B. & Prentice, I. C. 2025, *A unifying principle for global greenness
  patterns and trends*, Commun. Earth Environ. 6, 19, doi:10.1038/s43247-025-01992-0 [S,
  https://centaur.reading.ac.uk/122098]. Good, S. P., Noone, D. & Bowen, G. 2015, Science 349, 175–177 [2, via Cai].
- Beckage, B. et al. 2020, *Water limitation, fire, and savanna persistence: a conceptual model*, in Scogings & Sankaran (eds),
  Savanna Woody Plants and Large Herbivores, Wiley, ch. 19 [S, https://www.uvm.edu/~bbeckage/Manuscripts/savanna_Book_Ch%2019.pdf].
- Bond, W. J., Woodward, F. I. & Midgley, G. F. 2005; Sankaran, M. et al. 2005; Hogg 1994/1995; Wang-Erlandsson, L. et al. 2016;
  Rempe & Dietrich 2018; Fan et al. 2017 — as cited in `canopy_cover_sources.md`.
