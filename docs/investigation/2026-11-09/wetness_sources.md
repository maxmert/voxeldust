# The wet ground's sources: the saturated share of a node and the wet bands

Read-only literature pass, 2026-11-09, for the surface design's S4 (the wetness, ruling B220). Each item gives the published
form, its constants and units, the data it was fitted on, the citation, how it was read, and a verdict on whether it reads
only what the game holds: per 8 km node the annual rain, PET/P, temperature, soil depth and the climate cell's seasonal
air temperatures; per 16 m cell the heights, the steepest-descent drainage area, λ = ln(a/tanβ) and its rank within its node
(item 5 of `docs/investigation/2026-11-05/point_laws_sources.md`), the water bodies and the river channels. "Read at
source" means the primary text was read; "secondary" means a later paper, model documentation or code docs. Results
marked **(our derivation)** or **(our fit)** were worked out here from the cited equations or tables. They are not
published laws.

---

## 1. The variable infiltration capacity curve (Xinanjiang → Arno → VIC)

**Citations.**
- Zhao, R.-J., Zhuang, Y.-L., Fang, L.-R., Liu, X.-R. & Zhang, Q.-S. (1980). The Xinanjiang model. *Hydrological
  Forecasting* (Proc. Oxford Symposium), IAHS Publ. 129, 351–356.
- Zhao, R.-J. (1992). The Xinanjiang model applied in China. *J. Hydrol.* 135, 371–381. doi:10.1016/0022-1694(92)90096-E.
- Dümenil, L. & Todini, E. (1992). A rainfall-runoff scheme for use in the Hamburg climate model. In: O'Kane (ed.),
  *Advances in Theoretical Hydrology*, Elsevier, 129–157.
- Wood, E. F., Lettenmaier, D. P. & Zartarian, V. G. (1992). A land-surface hydrology parameterization with subgrid
  variability for general circulation models. *JGR* 97(D3), 2717–2728. doi:10.1029/91JD01786.
- Liang, X., Lettenmaier, D. P., Wood, E. F. & Burges, S. J. (1994). A simple hydrologically based model of land surface
  water and energy fluxes for general circulation models. *JGR* 99(D7), 14415–14428. doi:10.1029/94JD00483.
- Reick, C. H. et al. (2021). *JSBACH 3 — the land component of the MPI Earth System Model: documentation of version 3.2.*
  Berichte zur Erdsystemforschung 240, MPI-M. doi:10.17617/2.3279802.

**Read.** At source: Liang et al. 1994 (a scan of the JGR article, §2.1–2.3 and §3); the JSBACH 3.2 documentation §2.3.2.2,
which derives the curve step by step (eqs. 2.26–2.39) and notes that the published runoff formula carries a sign error in
Todini's text and in later papers (its footnote 9). Secondary: the NWS's Xinanjiang notes (II.3-XIN-SMA, 2002). Not read:
Zhao 1980, Zhao 1992, Dümenil & Todini 1992, Wood et al. 1992. JSBACH's footnote 11 says the distribution was proposed by
Zhao in 1977 in a paper that is not accessible, "so the empirical basis of this formula remains obscure".

**The distribution.** A grid box holds many local stores. Their capacities w are distributed by the cumulative curve
- f(w) = 1 − (1 − w/w_max)^b (JSBACH 2.26; ECHAM5 6.18; VIC writes A = 1 − (1 − i/i_m)^b_i, Liang eq. 13).
- w_max (m) is the largest local capacity, b (–) the shape. f(w) is the share of the box whose capacity is ≤ w.
- The local stores equalise to a common level w each step. The stores with capacity ≤ w are full: the **saturated share is
  f(w)**.

**From the box's water to the saturated share** (JSBACH 2.32–2.35; Liang eq. 17):
- W(w) = w − ∫₀ʷ f(x) dx = (w_max/(b+1))·[1 − (1 − w/w_max)^(b+1)].
- W_max = w_max/(1 + b): the box's whole capacity (m of water).
- 1 − w/w_max = (1 − W/W_max)^(1/(1+b)).
- Hence **f_sat = 1 − (1 − W/W_max)^(b/(1+b))**. The exponent b/(1+b) is confirmed.

**The runoff.** For a step's input Q, ΔtR_s/ρ_w = Q − (W_max − W) + [(b+1)W_max(1 − W/W_max)^(1/(1+b)) − Q]^(b+1) /
((b+1)^(b+1) W_max^b) while the bracket is ≥ 0, and Q − (W_max − W) otherwise (JSBACH 2.37). Its first term in Q
(JSBACH 2.29) is R_s = Q·f(w): **for small steps the store fills at dW/dt = P·(1 − f_sat) − E**.

**The saturated share for a given fill** (computed here from the formula):

| b | θ = W/W_max = 0.25 | 0.50 | 0.75 | 0.90 | 0.99 |
|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.003 | 0.007 | 0.014 | 0.023 | 0.045 |
| 0.1 | 0.026 | 0.061 | 0.118 | 0.189 | 0.342 |
| 0.3 | 0.064 | 0.148 | 0.274 | 0.412 | 0.654 |
| 0.5 | 0.091 | 0.206 | 0.370 | 0.536 | 0.785 |

**Calibrations.**
- Kings Creek, Kansas (the FIFE site): b_i = 0.008, fitted with D_s and W_s to streamflow (Liang 1994 §3).
- Xinanjiang (humid and semi-humid China; NWS notes, secondary): B is "a function of basin area, 0.1 for basins smaller than
  10 km² and 0.4 for basins of thousands of km²". The mean capacity WM is 80 mm (humid) to 180 mm or more (semi-humid). The
  impervious share IMP (streams, lake surfaces) "usually is more than 0.02".
- Liang 1994: b "would best be estimated using streamflow data". For GCMs it points to Dümenil & Todini's values.

**8 km node.** The curve reads only the node's relative fill θ = W/W_max (item 3) and one shape b. θ is computable. b is
not a quantity the game holds: published b values are streamflow fits or one region's guidance by basin area.
**Verdict: the curve fits; its b needs a law (item 2 fails, item 4c offers one).**

---

## 2. The shape b from the subgrid orography (ECHAM4/5, REMO, JSBACH)

**Citations.**
- Roeckner, E. et al. (2003). *The atmospheric general circulation model ECHAM5. Part I: Model description.* MPI-M Report
  349. doi:10.17617/2.995269.
- Reick et al. 2021 (item 1), §2.3.2.2 and Table 2.4.
- Dill, R. (2008). *Hydrological model LSDM for operational Earth rotation and gravity field variations.* GFZ Scientific
  Technical Report STR 08/09. doi:10.2312/GFZ.b103-08095.
- Hagemann, S. & Dümenil Gates, L. (2003). Improving a subgrid runoff parameterization scheme for climate models by the use
  of high resolution data derived from satellite observations. *Clim. Dyn.* 21, 349–359. doi:10.1007/s00382-003-0349-x.
- Roeckner, E. et al. (1996). *The atmospheric general circulation model ECHAM-4.* MPI-M Report 218.

**Read.** At source: ECHAM5 Report 349 §6.2.4 (eqs. 6.17–6.25) and JSBACH 3.2 §2.3.2.2 (eq. 2.27, Table 2.4). Secondary:
Dill 2008 §2.1.1, which describes the REMO/ECHAM4 "improved Arno scheme" (eqs. 7–8). Not read: Dümenil & Todini 1992,
Roeckner 1996 (the Tübingen mirror is gone; the typeset copy is blocked), Hagemann & Gates 2003 (title and journal via
Crossref only).

**The form** (ECHAM5 6.22; JSBACH 2.27; LSDM eq. 8):
- b = (σ_z − σ_0)/(σ_z + σ_max) for σ_0 ≤ σ_z ≤ σ_max.
- b = 0.01 for σ_z < σ_0, and b = 0.5 for σ_z > σ_max (JSBACH). LSDM writes b = max[(σ_h − σ_0)/(σ_h + σ_max); 0.01].
- σ_z (m) is the standard deviation of the heights inside the GCM box. LSDM computes it from GTOPO30 (30″); JSBACH reads
  ECHAM's orography field (ECMWF origin, its §C.4.5).
- σ_0 = 100 m (code `zorvari`). σ_max = 1000 m at T42 (code `zorvars`). JSBACH: "the latter being chosen as 1000 m × 64/nlat",
  with nlat the number of latitudes (667 m at T63). ECHAM5: "σmax is a resolution dependent maximum value so that b → 0.5
  for σz → σmax".

**The bounds are clamps, not physics.**
- The formula is zero at σ_0 and negative below it, and a negative b is not a distribution. The 0.01 floor is a numerical
  necessity. ECHAM5 calls σ_0 "a threshold value below which a small constant, b = 0.01, is applied".
- The formula tends to 1 as σ_z → ∞. At σ_z = σ_max = 1000 m it gives 0.45, then JSBACH steps to 0.5: a cap with a 0.05
  jump.
- σ_max scales with the grid as a resolution tuning.
- LSDM's rationale: steep boxes make more runoff, and their low parts saturate sooner "due to small scale hillslope flow
  processes". "Only in mountainous regions b differs significantly from 0.01."

**Flat ground (σ_z < 100 m).** b = 0.01 makes the scheme a plain bucket. Only 1.4 % of the box saturates at θ = 0.75 and 4.5 %
at θ = 0.99. When the box fills, the "traditional bucket approach" applies and the whole box overflows (ECHAM5 6.21). So
the flattest ground, where real wetlands lie, draws almost no wet patches until it is entirely saturated.

**Later replacement.** Hagemann & Dümenil Gates 2003 replaced the orography-based distribution with per-cell saturation
curves. Each curve has three parameters (w_min, w_max, b) fitted to high-resolution maps of soil water capacity (LSDM:
s/S = 1 − ((w_max − w_act)/(w_max − w_min))^b).

**8 km node.** σ_z of the 16 m heights inside a node is computable. But JSBACH's σ_max for an 8 km node on an Earth-sized
body (nlat ≈ 2 500) is 1000·64/2500 = 25.6 m, below σ_0 = 100 m. The piecewise rule then overlaps and is undefined. Its
constants were set for T21–T159 boxes of about 80–620 km.
**Verdict: does not transfer. It is a resolution tuning with two clamps, and it inverts the wetland signal on flats.**

---

## 3. W/W_max by season: Manabe's bucket

**Citation.** Manabe, S. (1969). Climate and the ocean circulation. I. The atmospheric circulation and the hydrology of the
earth's surface. *Mon. Wea. Rev.* 97(11), 739–774. doi:10.1175/1520-0493(1969)097<0739:CATOC>2.3.CO;2.

**Read.** At source: the GFDL scan (UNT web archive of gfdl.noaa.gov), pp. 742–744.

**The law (Manabe's equation numbers).**
- (18), after Budyko 1956: E = E₀ if W ≥ W_K; E = E₀·W/W_K if W < W_K. E₀ is the evaporability (PET). W is the soil moisture
  of the top 1 m.
- (20): **W_K = 0.75 × W_FC**, after Alpatev 1954: crop fields evaporate near E₀ "when soil moisture is not lower than 70 or
  80 percent of its field capacity".
- (21): if W < W_FC, dW/dt = R_A − E. If W = W_FC and R_A > E₀, dW/dt = 0 and runoff r_f = R_A − E₀. R_A is the rainfall rate.
- **W_FC = 15 cm** everywhere, after Palmer 1966, chosen from experience of annual runoff; "somewhat smaller than the median
  value of field capacity".
- (22)–(23): snow S has dS/dt = S_F − E − M_e. Melt M_e comes from the surface heat balance, and the soil is tracked under
  snow.
- The same constants survive in JSBACH 3.2: f_crit = 0.75 ("transpiration is not affected by the soil moisture stress")
  and f_wilt = 0.35 of the maximum soil moisture (`moist_crit_fract`, `moist_wilt_fract`).

**Stepping a season (our derivation).** Take a season of length Δt with constant liquid input P_s (rain plus the snowmelt
released that season) and constant PET_s.
- Manabe's own bucket is closed form in two regimes.
- Below W_K: dW/dt = P_s − PET_s·W/W_K. So W(t) = W\* + (W₀ − W\*)·e^(−t/τ), with W\* = P_s·W_K/PET_s and τ = W_K/PET_s.
- Above W_K: dW/dt = P_s − PET_s, linear up to W_FC, where the excess runs off.
- With item 1's runoff the fill obeys dθ/dt = [P_s·(1 − F(θ)) − PET_s·min(1, θ/0.75)]/W_max. F is the saturated-share
  curve. The equation is one-dimensional, monotone and stable; a few sub-steps a season integrate it.
- The year is periodic. Start at θ = 0.75 and repeat the seasons until θ at the year's end repeats.
- Frozen seasons. Precipitation is held as snow, and ECHAM5/JSBACH allow no infiltration into frozen soil. LSDM splits rain
  from snow linearly between −1.1 °C and +3.3 °C (Wigmosta et al. 1994, via Dill 2008).

**The steady-state check (our derivation).**
- Without drainage, the steady fill satisfies P·(1 − f_sat) = E.
- Where the steady fill reaches W_K, **f_sat = 1 − PET/P, whatever the curve's shape**. The saturated share then equals the
  saturation-excess runoff ratio.
- Where it does not, 1 − F(θ) = (PET/P)·θ/0.75, and the curve sets the share.
- ECHAM5 adds drainage, 0.05–0.9 slow and 0.9–1 fast (d_min = 2.8·10⁻⁷, d_max = 2.8·10⁻⁵ kg m⁻² s⁻¹, exponent 1.5; eqs.
  6.23–6.25). These are scheme constants with no published law. Without drainage, 1 − PET/P is an **upper bound** on the
  humid share. Real humid catchments pass much of their surplus as baseflow.

**8 km node.** The bucket reads the season's rain, PET and temperature and the node's soil depth.
- W_max = soil depth × the available-water fraction. Manabe's 15 cm in 1 m gives 0.15, a named Earth calibration (Palmer
  1966).
- W_max only sets the response time; W_K/W_max = 0.75 sets the shape.
- PET_s must come from the chain's own PET law evaluated on each season's temperatures, the same law that gives the annual
  PET/P. P_s comes from the climate record's seasons.
**Verdict: fits. It reads only held quantities plus two named calibrations (0.75, 0.15).**

---

## 4. Alternatives for the saturated share

### 4a. TOPMODEL's saturated area: m and T₀

**Citations.**
- Beven et al. 2021 (point_laws item 5).
- Niu, G.-Y., Yang, Z.-L., Dickinson, R. E. & Gulden, L. E. (2005). A simple TOPMODEL-based runoff parameterization (SIMTOP)
  for use in global climate models. *JGR* 110, D21106. doi:10.1029/2005JD006111.

**Read.** At source: both.

**The saturated area.**
- Saturated where λ_i > D̄/m + λ̄ (Beven 2021 eq. 7).
- T₀ drops out of the threshold.
- m (depth) comes from the exponential transmissivity, q = T₀·tanβ·e^(−D/m) (assumption A3). With K_sat ∝ e^(−fz), m is
  drainable porosity / f.

**No published law sets m or the decay f from soil depth or texture.**
- CLM 2.0's default f is 2.0 m⁻¹. At Sleepers River (Vermont) f = 3.0–4.0 m⁻¹ was the calibrated optimum (Niu 2005 §3).
- SIMTOP: F_sat = F_max·e^(−C_s·f·z∇). F_max is the share of cells with λ ≥ λ̄ (0.42 at Sleepers River). C_s = 0.5 is fitted
  to a gamma CDF. z∇ is the grid-mean water-table depth, which the game does not hold.
- Kirkby 1978 matched a single threshold, a/tanβ > 160 m²/m, to the saturated areas after spring snowmelt at Sleepers River
  WC-4 (Beven 2021 Fig. 2).

**Verdict: the rank fits; the share needs D̄/m, which has no law.**

### 4b. TOPMODEL with a linear transmissivity profile

**Citation.** Ambroise, B., Beven, K. J. & Freer, J. (1996). Toward a generalization of the TOPMODEL concepts: topographic
indices of hydrological similarity. *WRR* 32(7), 2135–2145. doi:10.1029/95WR03716.

**Read.** Not read. Its profile family (exponential, parabolic, linear) was read in Beven 2021 §5–6 and Fig. 7.

**The linear profile (our derivation, from A1–A2 with A3 replaced).**
- T = T₀·(1 − D/M), with M the drainable storage of the whole soil (porosity × soil depth). The steady flux is r·a_i =
  T(D_i)·tanβ_i.
- Hence D_i = M·[1 − (r/T₀)·a_i/tanβ_i]. Averaged as TOPMODEL does, r/T₀ = θ_L/⟨a/tanβ⟩ with θ_L = 1 − D̄/M.
- **Saturated where a_i/tanβ_i ≥ ⟨a/tanβ⟩/θ_L.** T₀, r and M all drop out.

**Caveats.**
- The threshold reads the arithmetic mean of a/tanβ, which is heavy-tailed: channels and flats dominate it, so channel and
  water cells must be excluded.
- Like the classical form, it saturates only the above-mean share when θ_L = 1.

**Verdict: reads only held quantities, but is unproven at 16 m.**

### 4c. TOPMODEL as a variable bucket: the curve's shape from the node's own λ (our derivation)

**The bridge.** Sivapalan, Woods & Kalma 1997 (*Hydrol. Process.* 11, 1307–1330) built TOPMODEL as a "variable bucket" by
fitting simulations. Not read.

**The closed form.**
- In TOPMODEL the local deficits are D_i = D̄ + m·(λ̄ − λ_i). They all shift together as D̄ changes, which is Xinanjiang's
  equal-level assumption.
- So the local capacities are c_i = m·(λ_ref − λ_i), and the saturated share at level s (in units of m) is F = share(λ_i ≥
  λ_ref − s).
- The relative fill is θ = mean(min(c_i, m·s))/mean(c_i). **m cancels**: F(θ) comes from the node's own λ distribution
  alone.
- λ_ref is the λ of the wettest hillslope cell (the first to saturate as θ leaves 0). Channel and water cells have c = 0, so
  F(0) is the channel and water share, Xinanjiang's IMP.
- This is item 1's curve with the node's measured λ distribution in place of the one-parameter b.
- Under it, m = W_max/mean(λ_ref − λ_i) follows from the bucket's capacity.
- Robustness of λ_ref, a single cell's extreme, is to be benched (compare the 99.9th percentile).

**Verdict: reads only held quantities; to be benched.**

### 4d. HAND

**Citations.**
- Rennó, C. D. et al. (2008). HAND, a new terrain descriptor using SRTM-DEM: mapping terra-firme rainforest environments in
  Amazonia. *Remote Sens. Environ.* 112, 3469–3481. doi:10.1016/j.rse.2008.03.018.
- Nobre, A. D. et al. (2011). Height Above the Nearest Drainage – a hydrologically relevant new terrain model. *J. Hydrol.*
  404, 13–29. doi:10.1016/j.jhydrol.2011.03.051.

**Read.** Secondary: Nobre's 2011 HESS-D referee comment (C2446–C2459), which quotes the J. Hydrol. paper's §3.2–3.5.

**What it gives.**
- HAND is a cell's height above the drainage cell its flow path reaches.
- Four soil environments on the Asu catena (central Amazonia, near Manaus): waterlogged, ecotone (vadose zone to ~2 m),
  slope, and plateau (vadose zone > 30 m).
- The 27 piezometers give water-table depth = 0.658·HAND − 2.89 (R² = 0.806), which is zero at HAND ≈ 4.4 m. The comment
  names "the 5 m indicating superficial saturation".
- The ecotone/upland thresholds and the slope separator were not confirmed.

**Verdict: computable from the 16 m ground and the game's channels.** But its threshold is one humid lowland's water table,
with no climate term, so it is a cross-check, not a law.

### 4e. Fan, Li & Miguez-Macho 2013

**Citation.** Fan, Y., Li, H. & Miguez-Macho, G. (2013). Global patterns of groundwater table depth. *Science* 339, 940–943.
doi:10.1126/science.1229881.

**Read.** At source: the Supplementary Materials §S2–S3.

**No closed form.** The water table is an equilibrium of a 2-D Darcy solve over eight neighbours.
- It is forced by recharge R = P − ET − Q_s taken from global land models, with the sea level as the head boundary (eqs.
  S1–S6).
- K = K₀·e^(−z′/f), with f = 120/(1 + 150 s) m and f > 5 m at a 1.25 km grid, or f = 100/(1 + 150 s) and f > 2.5 m at 30″.
- These constants were found by manual tuning over 549 616 North American wells, and "the constants in Eq. S7 depend on
  model grid resolution". A winter-temperature modifier handles frozen ground (S8).

**Verdict: no.** It needs a lateral groundwater solve and an external recharge, and its constants are grid-tuned with floors.

---

## 5. The wet bands at shores and banks

### 5a. Wave runup on a beach: Stockdon et al. 2006

**Citation.** Stockdon, H. F., Holman, R. A., Howd, P. A. & Sallenger, A. H. (2006). Empirical parameterization of setup,
swash, and runup. *Coastal Eng.* 53(7), 573–588. doi:10.1016/j.coastaleng.2005.12.005.

**Read.** Secondary: the py-wave-runup documentation of `Stockdon2006` and the USGS Data Series 602 readme (variables, sites,
gauges). The paper's PDF mirrors were blocked.

**The formulas.**
- Setup η̄ = 0.35·β_f·(H₀L₀)^½ (10). Incident swash S_inc = 0.75·β_f·(H₀L₀)^½ (11). Infragravity swash S_ig = 0.06·(H₀L₀)^½
  (12). Total swash S = (S_inc² + S_ig²)^½ (7).
- **R₂ = 1.1·(η̄ + S/2) = 1.1·[0.35·β_f·(H₀L₀)^½ + ½·(H₀L₀·(0.563·β_f² + 0.004))^½]** (19). We checked the constants:
  0.75² = 0.5625 and 0.06² = 0.0036.
- Dissipative beaches (ξ₀ < 0.3): R₂ = 0.043·(H₀L₀)^½ (18).
- ξ₀ = β_f/(H₀/L₀)^½ and L₀ = gT²/2π.

**Inputs.**
- H₀ is the deep-water significant height (local gauges reverse-shoaled by linear theory).
- T is the peak period.
- β_f is the foreshore slope over setup ± 2σ of the water level.

**Data.** Ten experiments at six sites: Duck NC (Duck82, Delilah, Duck94, SandyDuck), Scripps CA, San Onofre CA, Gleneden OR,
Terschelling NL and Agate Beach OR.

**Worked cases (computed here).**

| H₀ | T | β_f | R₂ | Horizontal band R₂/β_f |
|---:|---:|---:|---:|---:|
| 1 m | 8 s | 0.05 | 0.60 m | 12 m |
| 0.3 m | 3 s | 0.05 (ξ₀ = 0.34) | 0.12 m | 2.5 m |
| 2 m | 10 s | 0.08 | 1.39 m | 17 m |

**16 m cell.**
- The swash-wet band is R₂ high above the still level and R₂/tanβ wide. Add the tide's range from the almanac where tides are
  drawn.
- H₀ and T come from the sea's own wave law (the wind's spectrum, B107/B128; on lakes the fetch, B120).
- g enters through L₀. The five coefficients are Earth beach fits, a named calibration.

**Verdict: reads held quantities plus the game's wave law.**

### 5b. The capillary fringe by grain: Lane & Washburn 1946

**Citation.** Lane, K. S. & Washburn, D. E. (1946). Capillarity tests by capillarimeter and by soil filled tubes. *Proc.
Highway Research Board* 26, 460–473.

**Read.** At source: the TRB scan, Table 1 and text.

**The tests.** Eight New England soils: four gravels, three sands, one silt (a flood-plain soil). Classes 2, 4 and 6 are the
uniform sands and Class 8 the silt; the odd classes are taken to be the gravels, inferred from the text. Two rises were
measured:
- the **passive** rise (capillarimeter), which "roughly" matches "the lower zone of high saturation";
- the **active** rise (open tube, more than a year), which is the ultimate rise.

| Class | D₁₀ (mm) | Passive rise (cm) | Active rise (cm) | e (open tube) |
|---:|---:|---:|---:|---:|
| 1 | 0.82 | 6 | 5.4 | 0.27 |
| 3 | 0.30 | 20 | 19.5 | 0.29 |
| 2 (sand) | 0.20 | 20 | 28.4 | 0.45 |
| 5 | 0.11 | 60 | 82.0 | 0.27 |
| 4 (sand) | 0.06 | 68 | 106.0 | 0.45 |
| 7 | 0.03 | 112 | 165.5 | 0.36 |
| 6 (sand) | 0.02 | 120 | 239.6 | 0.68 |
| 8 (silt) | 0.006 | 180 | 359.2 | 0.93 |

**(our fit)** In the form h_c = C/(e·D₁₀), C = 0.12–0.33 cm² (active) and 0.10–0.18 cm² (passive). Terzaghi & Peck (1948)
quote 0.1–0.5 cm² (not read).

**Any body.** C carries Jurin's law, h = 2γcosθ/(ρ_w·g·r). For the same water and grain, the rise scales as g_Earth/g.

**16 m cell.**
- A bank or shore is visibly wet up to the passive rise above the water level. It is damp up to the active rise.
- The band is h_c/tanβ wide: from centimetres on gravel to a metre or two on silt. So it is mostly finer than a cell, and is
  drawn as a band in the detail map.

**Verdict: reads the grain (the substance laws' alluvium and sand) and g; a named Earth calibration.**

---

## Recommendation: the lawful chain from the node's water to the wet cells

1. **The node's fill per season, θ_s.** Step Manabe's bucket (item 3) through the year until it repeats. Inputs:
   - the season's liquid input (rain; snow held until a thawed season);
   - the season's PET from the chain's own PET law;
   - W_max = soil depth × 0.15;
   - the runoff split dW/dt = P(1 − F(θ)) − PET·min(1, θ/0.75). No drainage: it has no law.
2. **The saturated share, f_s = F(θ_s), with F from the node's own λ distribution (item 4c).** This is the Xinanjiang/Arno
   curve with its shape read from the node's terrain, and with no ECHAM σ-rule (item 2: a resolution tuning that is undefined
   at 8 km).
   - **The bench's control:** item 1's closed form with b by basin area (0.2–0.3 for a 64 km² node, our reading of
     Xinanjiang's 0.1–0.4 guidance).
   - **The steady check:** a humid node reads f = 1 − PET/P, the upper bound.
3. **Which cells.** A land cell draws saturated (mud, wet soil) when its λ rank in the node is ≥ 1 − f_s. Channel and water
   cells are always wet.
   - Optionally, add the cells whose local deficit, using m = W_max/mean(λ_ref − λ), is within the passive capillary rise.
4. **Shores.** On sea and lake shores, swash-wet up to R₂ above the still level (item 5a, with the game's own H₀ and T), plus
   the tide's range. Wet sand and wet rock fill R₂/tanβ of the 16 m ground's slope.
5. **Banks.** On river banks and lake shores, visibly wet up to the passive capillary rise of the bank's grain, damp up to the
   active rise (item 5b), each scaled by g_Earth/g.

**The named Earth calibrations:**

| Constant | Value | Source |
|---|---|---|
| Critical fill W_K/W_FC | 0.75 | Alpatev 1954 via Manabe 1969 |
| Available water per metre of soil | 0.15 | Palmer 1966 via Manabe 1969 |
| Rain/snow split | −1.1 / +3.3 °C | Wigmosta 1994 via Dill 2008, if used |
| Fallback shape b | 0.2–0.3 at 64 km² | Xinanjiang, by basin area |
| Runup coefficients | 0.35, 0.75, 0.06, 1.1, 0.043 | Stockdon 2006, US and Dutch beaches |
| Capillary rises | the table in 5b | Lane & Washburn 1946, New England soils |

λ_ref's robustness (a single cell against a high percentile) is a bench measurement, not a constant.

**Rejected:**
- ECHAM's b(σ): two clamps, a grid tuning, and wetlands on flats removed.
- TOPMODEL's m and SIMTOP's f: site calibrations, and they need a water-table depth.
- HAND classes: one Amazon site.
- Fan 2013: a lateral solve with grid-tuned floors.

---

## What could not be read at source

| Source | What was read instead |
|---|---|
| Zhao et al. 1980; Zhao 1992 (Xinanjiang) | The NWS Xinanjiang notes; the JSBACH 3.2 derivation |
| Dümenil & Todini 1992 | ECHAM5 Report 349 §6.2.4; JSBACH 3.2 §2.3.2.2 |
| Wood, Lettenmaier & Zartarian 1992 | Liang et al. 1994; JSBACH 3.2 |
| Roeckner et al. 1996 (ECHAM-4, Report 218) | ECHAM5 Report 349; Dill 2008 (ECHAM4-based SLS) |
| Hagemann & Dümenil Gates 2003; Hagemann 2002 (Report 336) | Dill 2008 §2.1.1 |
| Ambroise, Beven & Freer 1996a; Sivapalan et al. 1997 | Beven et al. 2021 §5–6; the derivations marked ours |
| Rennó et al. 2008; Nobre et al. 2011 | Nobre's 2011 HESS-D referee comment quoting the J. Hydrol. text |
| Stockdon et al. 2006 | The py-wave-runup docs; USGS DS 602 readme |
| Terzaghi & Peck 1948 | — (only its C range is quoted, unverified) |

**Open:**
- No published law gives the drainage of a bucket or TOPMODEL's m from body-general facts.
- The ecotone/upland HAND thresholds were not confirmed.
