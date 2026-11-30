# Loose rocks by law: sources (read 2026-11-30)
(B326's sources: read by a read-only research agent of this session; downloads in the session's scratch `papers/rocks/dl/`.)

Tags: [S] read in the source (text in `dl/`); [S-abs] the source's own abstract (Crossref/publisher record, `dl/crossref*.txt`);
[S-f] through a fetch/search summary of the source page; [2] quoted by another source (named). Units as in the source.

## 1. Hillslope clasts: size from fractures, erosion, weathering; cover
- **Sklar et al. 2017, Geomorphology 277:31** [S] `dl/sklar2017.txt`. Latent block from joint sets: `V_b = S1·S2·S3·sinγ1·sinγ2·sinγ3`,
  `D_b = V_b^(1/3)` (Palmström 2005). Initial size by MASS: Rosin–Rammler `P(>D) = exp(−(D/k)^n)` (eq 5), Weibull density (eq 6);
  or fractal `N(>D) = k·D^−DF`, DF 2–4 for fractured rock (Blenkinsop 1991) (eq 7–8). Weathering transform `D_c = D_min^W · D0^(1−W)`,
  0 ≤ W ≤ 1 (eq 17); `W = F_SM · (P/P_max)^b · exp[−(E_a/R)(1/T − 1/T_max)] · [1 − ((E−E_SK)/(E_KU−E_SK))^φ]` (eq 21), with
  b = 0.5, E_a = 60 kJ/mol (chemical depletion in granitic terrain, Riebe 2004; West 2005), φ = 2/3; T_max 25 °C, P_max 500 cm/yr,
  k, n and **E_SK, E_KU "for illustration only"** (uncalibrated). Size-dependent rind: `W_D = λ·W/D0` (eq 23).
  Residence: `R_t = H_w/E` (eq 2); with soil production `E = E0·e^(−H/β)`: `R_t = (β/E)·ln(E0/E)` (eq 15); soil travel times
  exponential `P(τ) = e^(−τ/R_t)/R_t` (Mudd & Furbish 2006). Bare slopes where E > E0; E0 at the soil–bedrock transition 0.03–3.0 mm/yr
  (Larsen 2014; Milodowski 2015) [2]. Frost-cracking window −8 to −3 °C (Walder & Hallet 1985; Hales & Roering 2007) [2].
  Inyo Creek (granodiorite, 17 point counts of 100 m²): boulder (>256 mm) area fraction shows NO trend over 700 m of elevation;
  cobble/gravel rises, soil/scree falls with elevation [S]. Surface boulder COVER is not predicted by the framework.
- **Verdian et al. 2021, ESurf 9:1073** [S] `dl/verdian2021.txt`. 15 cliff–talus pairs, California (granodiorite, andesite, basalt,
  metasediment, pillow basalt, chert; MAT 1–14 °C, MAP 705–1481 mm). Median talus size ∝ median fracture spacing with log–log slope
  ≈ 1 (p > 0.45): b-axis +42 % on average, a-axis ×~2.5, c-axis −52 %; geometric SD of b-axis = that of spacing (1:1); both best fit
  by a **Weibull** (chert the exception). Spacing medians 10–390 mm. Talus sampled by surface point counts. Timescales `T_P = F50/E`,
  `T_R/T_P = H_w/F50` (eq 1–3): latent size dominates where T_R/T_P ≪ 1 (bare rock), weathering where ≫ 1. Swiss Alps talus is
  uniform in size across tenfold spacing (frost cracking's own scale; Messenzehl 2018) [2].
- **Neely et al. 2019, EPSL 522:186** [S] `dl/neely2019.txt`. San Gabriel vs San Jacinto Mts (granitic, fracture density 5×):
  bare bedrock 21 % vs 48 % of steep catchments; >20 % exposure once mean slope > ~35° (at ~0.2 / 0.1 m/kyr); extrapolated 100 % bare
  at 49° / 57°; a soil mantle kept on 30–50 % even at 2.2 / 0.6 m/kyr; bare slopes 8–9° steeper than soil slopes.
- **Neely & DiBiase 2020, JGR-ES 125** [S-abs]. 274 point counts: grain size COARSENS downslope with drainage area on hillslopes and
  colluvial channels, then fines in fluvial channels; rises with erosion rate on soil-mantled slopes; once bedrock emerges it stops
  responding to erosion and reflects fracture spacing.
- **Sklar et al. 2020, ESPL (doi 10.1002/esp.4849)** [S-abs]: bimodal hillslope sizes; the coarse bouldery mode is invariant with
  elevation, the fine mode shifts cobble→gravel→sand down-valley. **Riebe et al. 2015, PNAS** [S] `dl/riebe2015.txt`: colder, steeper,
  less vegetated slopes yield coarser sediment (qualitative). **Attal et al. 2015, ESurf 3:201** [S]: Feather River tonalite, soil D50
  ×10 and fraction >1 mm ×2 from slope 0.38 to 0.83; above 0.7 landslides/scree supply D50, D84 >10× the soils'.
- **Marshall & Sklar 2012, ESPL** [S-abs]: rock-fragment mass fraction and D50 correlate by a power law that differs between warm
  Hawaii and cold Sierra/Cascades; lower rainfall → more fragments, bimodal, surface-enriched.
- **Cover vs slope (regressions, site-bound):** Simanton et al. 1994 (Walnut Gulch AZ, 61 points, 2–61 %): `Rfc[%] = 2.32 + 16.21·ln S[%]`
  [2: Nearing 2017, `dl/nearing2017.txt`]; mechanism = erosion pavement (lag left as fines are removed). Poesen et al. 1998 (SE Spain)
  [S-f]: cover convex-upward with gradient, surface D50 linear with gradient. Readings only, not laws.
- **Glade, Anderson & Tucker 2017, Geology 45:311** [S-abs]; Glade & Anderson 2018 JGR-ES [S-f, slides `dl/glade_csdms2018.txt`]:
  blocks released from a resistant bed, dam soil, weather at a constant rate, move discretely; analytic steady slope **S ∝ D/x_s**
  (block size over spacing); block size declines downslope. Exact equations NOT read (paywalled; Wiley refuses fetch).
- **Shobe, Tucker & Rossi 2018, JGR-ES 123** [S] `dl/shobe_jgr_colorado.txt`: bed cover by blocks `f_c = 1 − exp(−ΣA_b)` (overlap,
  Turowski 2007) — the Boolean form usable for any surface.

## 2. Rock-abundance model (Mars) and airless bodies
- **Golombek & Rapp 1997, JGR-Planets (doi 10.1029/96JE03319)** [S-abs]; equation restated in **Golombek et al. 2021, ESS** [S] `dl/golombek2021_insight.txt`:
  `F_k(D) = k·exp(−q(k)·D)`, `q(k) = 1.79 + 0.152/k` (D in m; F_k = cumulative fractional AREA of rocks ≥ D; k = total rock area).
  Fit to Viking 1 & 2 near-field stereo counts; "a variety of rocky locations on the Earth formed by a number of geologic processes"
  follow the same exponential shape (site list and their k: NOT FOUND, paywall). Basis: fracture/fragmentation theory; repeated
  fragmentation gives a negative-binomial ≈ exponential/Weibull (Charalambous 2014) [2: Golombek 2021]. Follows counts down to ~0.03 m.
  Readings: Mars mode 8 %; Viking 2 ~20 %; Pathfinder 19 %; Spirit 5 %; InSight ~3 %; Phoenix 2 %; HiRISE (>1.5 m, ~10 M rocks)
  30–90 % in crater rock fields, 10–30 % less dense fields, 0–10 % background (Golombek 2008 [S-abs]). Number per area is the
  numerical integral of the area law [S]; analytically `n(D) = 4·k·q·e^(−qD)/(π·D²)` per m per m² (derived here, not in source).
- **k from surface properties:** only remote sensing (thermal differencing; rock-population effective inertia 1 700–2 100 SI,
  Golombek 2003 [S-abs]). No geological law for k: NOT FOUND. Craddock & Golombek 2016 (Icarus 274) [S-f]: terrestrial basaltic
  rock populations of varied origin also follow exponential SFDs.
- **Moon — Bandfield et al. 2011, JGR 116:E00H02** [S] `dl/bandfield2011.txt`: rock abundance = area fraction of rocks ≳ thermal skin
  (~0.5–1 m); global mean (±60°) **0.004**; maria/highlands 0.2–0.5 %; rocks persist only on the youngest surfaces or steep slopes where
  mass wasting stops mantling. King crater peak (LROC, 769 blocks): `c(≥d) = 0.082·d^−1.326` (d in m) — a POWER law, 8.2 % ≥ 1 m.
- **Mazrouei et al. 2019, Science 363:253** [S]: `RA95/5 = 0.33·(age/Ma)^−0.50` (craters ≥ 10 km, Diviner; joint fit 0.34, −0.51);
  Ghent et al. 2014 Geology [S-f] gave exponent −0.46 (9 craters, 10–1000 Ma).
- **Basilevsky et al. 2013, PSS (doi 10.1016/j.pss.2013.07.011)** [S-f] and 2015 LPSC [S] `dl/basilevsky2015_lpsc.txt`: boulders ≥ 2 m on 12 crater rims (150–950 m,
  2–300 Ma): median survival 40–80 Ma, 99 % destroyed by 150–300 Ma (impacts; thermal fatigue discussed). **Nypaver et al. 2021**
  [S]: rims of 0.5–2 km craters keep exposing boulders for > 3 Ga as regolith creeps downslope.

## 3. Talus and scree below cliffs
- **Runout** — Jaboyedoff & Labiouse 2011, NHESS 11:819 [S] `dl/jaboyedoff2011.txt`, quoting [2]: Evans & Hungr 1993 shadow angle
  from the cliff foot **27.5°** (Canadian Rockies cases; as low as 24°); Lied 1977 all blocks stop at 28–30°; Onofri & Candian 1979
  (energy line from source) 50 % stop above 33.5°, 72 % above 32°, 100 % above 28.5°; Wieczorek 1999 22° (Yosemite). Jaboyedoff:
  stop points Gaussian in tan φp (central-limit argument); fit of the compiled data **φp = 34°, SD 1.62°**; talus repose 32–38°
  (Evans & Hungr), 26–41° (Jomelli & Francou 2000), 36–37°; 35° the upper limit for a sphere pile.
- **Travel and sorting** — Kirkby & Statham 1975 [2: Furbish et al. 2021a, ESurf 9:539, eq 85, `dl/furbish2021a.txt`]:
  `μ_x = ε²·h·sin²θ / (μ_d·cosθ − sinθ)` (fall height h, slope θ, restitution ε, dynamic friction μ_d); Furbish 2021: travel distances
  exponential to generalized-Pareto by the Kirkby number. DiBiase et al. 2017 JGR-ES [S-abs]: travel distance grows with D / (<1 m)
  roughness. Statham 1976 ESP [S-abs]: scree concave, below repose, well sorted downslope (Skye). A size law for μ_d(D) is NOT closed
  (Furbish 2021b [S]: "need for further clarity"). Bithell et al. 2014 DEM [S] `dl/scree_cam.txt`: final scree angle ≈
  0.043·φ_internal + 17.5°; rock core under the scree by Fisher / Fisher–Lehmann.
- **Rockwall retreat (supply)** — Moore et al. 2009 ESPL 34:1339 [S-abs]: 40 Sierra Nevada cliffs, talus since LGM, 0.02–1.22 mm/yr
  (mean 0.28), exponential decrease with Slope Mass Rating; joint orientation the key factor. Verdian 2021 Table 2 [S]: same cliffs,
  denser fractures → faster retreat (0.02 mm/yr at 330 mm spacing to 0.68 mm/yr at 60 mm). Draebing et al. 2022 [S]
  `dl/draebing2022.txt`: Alps compilation — below 2 500 m long-term 0.25–0.5 mm/a; above 2 500 m up to 3.2 mm/a long-term, short-term
  to 14.4 mm/a; glacier headwalls 1.9–8.4 mm/a; erosion rises with elevation (frost cracking, permafrost, paraglacial). Messenzehl
  2018 [S-abs]: frost cracking, permafrost, rock mass strength and joint orientation set talus block size. André 1997, Krautblatter
  2012: NOT READ.

## 4. Boulders in channels
- **Lamb, Dietrich & Venditti 2008, JGR 113** [S] `dl/lamb2008.txt`: `τ*_c = 0.15·S^0.25` (flume + field compilation, r² 0.41).
  **Prancevic, Lamb & Fuller 2014, Geology** [S]: τ*_c ≈ 0.16 at 19.6°; beyond θ ≈ 22° the bed fails as a debris flow first.
- **Shobe et al. 2018** [S]: blocks reach the channel as a Poisson process, mean `N_b = ε̄_c·γ·dt` per channel length (γ "delivery
  efficiency", only a sensitivity range 0–5 m⁻²); uniform D0 set by fracture density; `f_c = 1 − exp(−ΣA_b)`; drag on blocks
  `τ_block = ρ g h S·σ_D/(1+σ_D)`, `σ_D = ½·C_D·β²·h_b·D/λ²`, C_D = 0.8 (cube, Carling & Tinkler 1998); motion by force balance
  (Lamb 2015), hop exponential with mean one diameter; wear `dD/dt = −k_bb·(τ_block − τ_cb)` (k_bb, τ_cb uncalibrated).
- **Thaler & Covington 2016, JGR-ES** [S-abs]: Buffalo River AR — caprock sandstone boulders stranded where stream power cannot move
  them; channel steepness tracks boulder size and % boulder cover, not local lithology. **Glade et al. 2019, Geology 47:650** [S]:
  cap rock is a line source of blocks, size = cap thickness × joint spacing. **Neely & DiBiase 2023 (EGU abstract)** [S-abs]:
  colluvial (debris-flow) channels lengthen with coarser supply; their beds move by mass-wasting thresholds, fluvial reaches by Shields.

## 5. Spatial pattern
- Clasts on sand, Mars (Gale) and Earth (Gobi): Clark–Evans **R = 1.27–1.46**, more even than Poisson, often hyperuniform; driven by
  wind and ripples (Zhu et al. 2023 preprint [S] `dl/zhu2023_hyperuniform.txt`). Spirit plains clasts evenly spaced, near crater rims
  less so (Ward et al. 2005 GRL [S-abs]); more even than Poisson except on coarse young ejecta (Pelletier 2009) [2: Zhu].
- Mars northern plains, > 20 M boulders: clustered, the degree varying with latitude and ground ice; near-random at Alba Mons
  (2024 JGR-Planets, doi 10.1029/2024JE008387) [S-abs].
- Earth hillslopes, talus, channels: NO published pair-correlation or nearest-neighbour statistic found (NOT FOUND). Only model
  assumptions: Poisson delivery (Shobe 2018 [S]); blocks dam soil (Glade 2017); tree-throw lifts rocks to the surface (Phillips 2005
  ESPL [S] `dl/phillips_rockfrags.txt`).
- Bed thickness sets joint spacing: spacing/thickness ≈ 1.0 at fracture saturation (Bai & Pollard 2000, JSG 22:43) [S-f].

## Candidate law set for the game
1. **Latent size (every rock cell):** Weibull by number `P(>D) = exp(−(D/λ)^n)` with the scale from the joint spacing — layered
   beds: spacing ≈ bed thickness (Bai & Pollard 2000, saturation ratio ~1); massive rock: from the family's fracture state. Surface
   b-axis median = 1.42 × median spacing, spread equal to the spacing's (Verdian 2021; calibration: 15 California cliff–talus pairs).
   OPEN: the shape n per family (Verdian give it only in plots) and a fracture-state → spacing law for igneous/metamorphic rock.
2. **Size on soil-mantled slopes:** Sklar's transform `D_c = D_min^W·D0^(1−W)` with the Arrhenius/rain CWP (E_a 60 kJ/mol, b 0.5;
   granitic calibration) and residence `R_t = H/E` from the game's soil depth and erosion; on bare rock W = 0 (Verdian: T_R ≈ 0).
   OPEN: E_SK, E_KU (Sklar: illustration only), F_SM per family, and a lawful W(T_R/T_P).
3. **Cover:** bare-rock share and cliffs supply clasts directly; on soil the cover is the Boolean `c = 1 − exp(−ΣA_i)` (Shobe form)
   of the surviving coarse clasts. Its NUMBER density needs a supply–breakdown balance (supply = erosion × coarse fraction; loss =
   clast breakdown lifetime): Earth boulder breakdown rates NOT FOUND (Putkonen 2014 named by Sklar, not read). Readings to check
   against, not to tune to: Walnut Gulch ln-slope law; Golombek's 2–20 % Mars sites; Neely's 21–48 % bare rock.
4. **Size–cover coupling (no water, or a check):** Golombek `F_k(D) = k·e^(−(1.79+0.152/k)D)` fixes the size law from the cover k
   (Viking + Earth analogs). Airless bodies: `k(t) = 0.33·(t/Ma)^−0.5` on ejecta of craters ≥ 10 km (Diviner, Moon), background 0.004,
   boulders ≥ 2 m half gone in 40–80 Ma; the Moon's own block SFD is a power law (`0.082·d^−1.326`), so OPEN: exponential (Mars) or
   power (Moon) per body, and how both scale with gravity and impact flux (no law found).
5. **Talus:** cliff cells (slope ≥ the family's critical angle) shed their latent distribution at the wall's retreat rate (the
   game's erosion; readings 0.02–1.22 mm/yr Sierra, 0.25–3.2 mm/a Alps) over the wall's exposure time; deposit from the cliff foot,
   stops Gaussian in tan φp (34° ± 1.6°), none beyond the 27.5° shadow line (Evans & Hungr; Canadian Rockies); apron at repose
   32–38°; coarser toward the toe (Statham 1976) — the per-size runout `μ_d(D/roughness)` is OPEN.
6. **Channels:** a clast stays as lag where `D > τ_b / ((ρ_s−ρ)·g·τ*_c)`, `τ*_c = 0.15·S^0.25` (Lamb 2008); above ~22° the channel is
   colluvial (Prancevic 2014); its blocks are the adjacent hillslope/talus clasts reaching the bank, cover `1 − exp(−ΣA_b)`.
   OPEN: delivery efficiency γ (uncalibrated) and in-channel wear constants.
7. **Placement:** a Poisson (Boolean) process at each cell's density is the only form consistent with the cover law used; Earth
   hillslope clustering is unmeasured (NOT FOUND); evidence elsewhere is mixed (even on wind-worked sand, clustered on Mars plains).
