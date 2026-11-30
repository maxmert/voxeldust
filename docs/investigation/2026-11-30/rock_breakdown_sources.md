# Loose rocks by law: the AMOUNT (supply against breakdown, burial, transport). Sources read 2026-11-30
(B327's second form's sources: read by a read-only research agent of this session; downloads in the session's scratch `papers/rocks/dl/breakdown/`.)

Tags: [S] read in the source (text in `dl/breakdown/`); [S-abs] the source's own abstract (OpenAlex record, `dl/breakdown/oa*.txt`);
[S-f] a fetch/search summary of the source page; [2] quoted by another source (named); [code] a model's published source code (read as
text, never run). Follows `rock_sources.md` (size, runout, lag, Boolean placement settled there). Wiley/AGU full texts refused fetch.

## 1. A published supply–loss balance for surface clast cover (the form)
- **Osterkamp, Toy & Lenart 2006, ESPL 31:1–14** [S] `osterkamp2006.txt` (rock veneers by root throw; Westcliffe, Colorado, 2395 m,
  425 mm/yr, lodgepole/mixed conifer, friable Sangre de Cristo sandstone, till, colluvium). Uses Toy & Osterkamp 1999's equilibrium
  model **`A = M·L/(1 − e^(−L·t))`** (eq 2) — i.e. `dM/dt = A − L·M`, `M(t) = (A/L)(1 − e^(−Lt))`, steady `M* = A/L`: A = influx of rock
  mass to the surface per area per time, M = stored surface rock mass, L = fractional loss rate [1/t]. Calibrated: A ≈ 11 t km⁻² a⁻¹
  (fresh pits: 1.1 % of the transect, 90 % rock cover, mean clast thickness 0.057 m, 2.0 g/cm³), M ≈ 1 230 t km⁻², **L ≈ 0.9 per century;
  balance reached in ~700 yr**; it implies sandstone clast surface wasting **~0.14 mm/yr** (a 100 mm clast gone in ~700 yr), against
  Rapp 1960's 0.34–0.5 mm/yr on Spitsbergen sandstone [2]; granite, greywacke, diabase, andesite, basalt "much slower" (Watanabe 1990)
  [2]. Root-throw disturbance p = 0.95 % of area per century, area ever disturbed `F = 1 − (1 − p)^t` (eq 1). Background cover of clasts
  > 10 mm: **1.1 % on colluvium, 7.4 % on till, 10.6 % on bedrock** (readings). Two stages of any veneer: coarse clasts brought up
  (freeze–thaw, wet–dry, root throw, dust accreting beneath, colluvium/till) then fines removed by water or wind; a full veneer only where
  influx exceeds outflux.
- **Lodes, Scherler, van Dongen & Wittmann 2023, ESurf 11:305** [S] `lodes2023.txt` (granitoids, Chilean Coastal Cordillera: Nahuelbuta
  humid-temperate, La Campana Mediterranean, Santa Gracia semi-arid). Two-stage exhumation: a boulder is buried while the soil lowers at
  ε_s, then protrudes while its top lowers at ε_b; exposure time **`t₂ = z/(ε_s − ε_b)`** (eq 2, z = protrusion). 10Be-fitted pairs (Table 2,
  m/Myr, soil → boulder): NA 15–20 → 10–15, 18–20 → 15–18; LC 70–90 → 40–60, 120–140 → 80–120; SG 12–15 → 10–12, 19–21 → 18–20,
  6.5–7.5 → 4–5.5. So **r = ε_b/ε_s ≈ 0.6–0.95 (median ~0.77)**; bedrock and boulders 5–15 m/Myr on low slopes, ~40–140 m/Myr on the
  steep Mediterranean slopes (toppling boulders), bedrock there ~22 m/Myr; exhumation times 7–870 kyr. Denudation rises with fracture
  density across a ridge (NA).
- **Glade, Anderson & Tucker 2017** / **Glade & Anderson 2018 (JGR-ES 123:26)** [S-abs]: the 2018 analytic solutions "relate ramp length,
  slope, block size and layer dip to incision rate, block velocity and block weathering rate" — equations NOT READ (Wiley refused).
  Their codes [code]: `Hogback.py` (Glade, GitHub Glader011235/Hogback) — soft rock `ẇ = 1e-3·e^(−H/0.1)` m/yr, blocks `ẇ/100`
  (= 1e-5 m/yr) under the same soil damping, ratio "user-set relative weathering"; BlockLab `hogLab` (Glade & Shobe) — a block shrinks
  linearly at `max_block_weathering_rate = 5e-5` m/yr. Model choices, NOT calibrations.

## 2. Breakdown (weathering) rates of exposed rock and boulders on Earth
- **Portenga & Bierman 2011, GSA Today 21(8):4** [S] `portenga2011.txt`: 450 bare outcrops (10Be): mean 12 m/Myr, median 5.4; igneous
  8.7 ± 1.0, metamorphic 11 ± 1.4, sedimentary 20 ± 2.0; temperate 25 ± 2.5, polar 3.9 ± 0.39 m/Myr; fastest near MAT ~10 °C; five
  parameters explain only 32 % (MAP the strongest). Basins (mean 218, median 54) erode > 15× faster than outcrops — weathering is faster
  under soil. Readings by class, not a law.
- **André 2002, Geogr. Ann. 84A** [S-abs] (Abisko–Riksgränsen, 68°N, 3 200 measurements on ice-polished outcrops, 10 kyr): surface
  lowering **0.2 mm/ka homogeneous crystalline, 1 mm/ka biotite-rich crystalline, 5 mm/ka carbonate**; up to 10× in pits and joints;
  granular disintegration of crystalline rock "at the same rate whatever the environment", carbonate solution strongly climatic.
- **Mushkin et al. 2014, Geology** [S-abs] (Negev, hyperarid, eight terraces 5–87 ka, lidar roughness spectra): boulder diminution by salt
  shattering, rate rises with rock size and falls as an inverse power law of surface age, **> 20 mm/kyr at first to < 1 mm/kyr within
  ~60 kyr**. **2026 JGR-ES (doi 10.1029/2025JF008288)** [S-abs]: 2 221 clasts — fracture number and length grow fast in the first ~10 kyr,
  then slow exponentially to ~150 ka. → a clast's breakdown rate is NOT constant in time.
- **Eppes et al. 2018, Geology 46:951** [S] `eppes2018.txt`: 20 Blue Ridge outcrops (quartzite, granite, metasandstones), 10Be 1.16–32.3
  m/Myr; erosion correlates with Charles' law parameters `da/dt = A·(K_I/K_IC)^n` (n 20–200 in rocks) at R² > 0.85, not with compressive
  strength (R² 0.6). Four rock units only; regression constants only in figures. **Eppes & Keanini 2017, Rev. Geophys.** [S-abs]: all
  mechanical weathering is climate-dependent subcritical cracking; linear humidity rise → exponential crack-rate rise. No calibrated law.
- **Fletcher & Brantley 2010, AJS 310:131** [S] `fletcher_brantley2010.txt` (Luquillo, Puerto Rico, corestones): linear kinetics, the
  corestone diameter shrinks at **`K(γc_R)^N = V·S₀/(6L*)`** (V = weathering-front advance, S₀ = initial joint block, 3L* = profile
  thickness); fit **S₀/3L* ≈ 0.02**, so the diameter shrinks at ~1 % of V (V = 10–65 m/Myr there). Subsurface only.
- **Colman & Pierce 1981, USGS PP 1210** [S] `colman_pierce1981.txt`: weathering rinds on andesite/basalt clasts in western US moraines
  grow at a decreasing rate, best fit `d = k·log t` (West Yellowstone), k calibrated per area (rock type + precipitation); a rind, not a loss.
- **Talus and rockwall supply (adds to `rock_sources.md` §3)**: Hinchliffe & Ballantyne 1999 (basalt, Trotternish, Skye) [S-abs]: talus
  volume → 0.25–0.45 m/ka retreat since 17.5 ka, ~70 % by rockfall, ~30 % by granular weathering (now ~0.10 m/ka); 80 % of it in the
  paraglacial 17.5–11.5 ka. Hales & Roering 2005, Geology 33:701 [S-abs]: scree mantles up to **70 % of slopes** east of the Southern
  Alps divide, 70 % of scree at 1 200–1 600 m; rockfall erosion < 0.1 mm/yr at the Main Divide, ~0.6 mm/yr in the scree-dominated east.
- **Frost cracking** — Anderson 1998, Arct. Alp. Res. 30 [S-abs]: frost cracking scales with time spent inside a sub-zero "frost cracking
  window"; granite diffusivity 1.7 mm²/s (Laramie Range). Hales & Roering 2007, JGR 112 F02033 [S-abs]: segregation-ice model; intensity
  and depth set by MAT (positive MAT: intense in the top metre, ≤ ~4 m; negative MAT: 0.5–8 m); rockfall nucleates where it peaks. Its
  index [2: Draebing & Mayer 2021, JGR-ES, `draebing_mayer2021.txt`]: **FCI = Σ |∂T/∂z| over depths and times with −8 °C < T < −3 °C
  and water available** (T > 0 °C at the surface with a negative gradient, or > 0 °C at 10 m depth with a positive one); Walder & Hallet
  1985 and Rempel et al. 2016 give crack length / porosity change from ice pressure (Kc, permeability 10⁻¹⁸–10⁻¹⁴ m²). Delunel et al. 2010
  (EPSL 293:72) [S-f]: FCI explains > half of the variance of 12 Écrins catchment rates (0.27–1.07 mm/yr). A conversion FCI → m/yr:
  NOT FOUND (an index, rated by rank only).
- **Putkonen, Morgan & Balco 2014, Geomorphology 219:192** [S-abs of AGU 2014/GSA 2012]: McMurdo Dry Valleys boulders shed fragment
  trails; source boulders spall a fragment **> 250× more often** than a fragment re-breaks; sandstone fragments travel ~10× farther than
  granitic/metamorphic ones; trail length grows with slope. Rates NOT FOUND (paper closed).

## 3. Cover laws on soils and pavements (supply by exhumation)
- **Govers, Van Oost & Poesen 2007 (EGU; paper Geoderma 2006)** [S-abs] `govers_egu2007.txt`: SPEROS with selective removal of fines
  reproduces SE Spain's semi-logarithmic cover-vs-slope on abandoned land; the patterns form in DECADES (fast against geologic time).
- **McFadden, Wells & Jercinovich 1987, Geology 15:504** [S-abs]: Cima pavements are "born and maintained at the surface" — dust
  accretes beneath the stones (no deflation lag). **Pelletier, Cline & DeLong 2007, ESPL 32:1913** [S-abs]: pavements need tens of kyr to
  develop on a new surface, heal in decades–centuries; equation NOT READ.
- **Golombek et al. 2006, JGR 111 E12S10** [S-f]: Mars deflation ~0.01–1 nm/yr at Pathfinder/Viking/Gusev since ~3.5 Ga — clasts there
  barely break down; cover is the supply's history.
- A lag/exhumation cover law with a constant (cover from coarse fraction × eroded depth): NOT FOUND at source (Poesen & Lavee 1994 named
  as the review; Simanton's ln-slope is a site regression, `rock_sources.md`).

## 4. Airless bodies
- **Hörz et al. 1975** [2: Bandfield 2011 §65]: median survival **~10 Myr for 0.1 m, ~100 Myr for 1 m rocks** (micrometeoroid abrasion and
  rupture; survival ∝ D). **Basilevsky et al. 2013** [2: El Mir 2019; Basilevsky 2015 `../basilevsky2015_lpsc.txt` S]: observed lunar
  breakdown ≥ 5× the Hörz model; half the boulders gone in tens of Myr, 90–99 % by 200–300 Myr; no rims of 20 cm rocks or fillets at
  50 Ma North Ray → impacts dominate on the Moon. Basilevsky 2015 [S]: meter-boulder survival relative to the Moon from each body's
  flux and impact speeds: Mercury ×2, Phobos/Deimos/Itokawa ×~1, Eros ×0.3, Vesta/Ceres ×0.03, Trojans ×10.
- **El Mir, Ramesh & Delbo 2019, Icarus** [S] `elmir2019.txt`: thermal fatigue by Paris' law `da/dN = C(ΔK_eff)^n`, **C = 3×10⁻⁴,
  n = 3.84** (Carrara marble, Migliazza 2011; Delbo 2014's meteorite tests within 30 %); below the diurnal skin depth (~7 cm for a 6 h
  C-type at 1 au) `t_f ∝ d^(1−n)` (bigger breaks sooner), above it `d ∝ t^(1/(n−1))` (bigger survives longer); impacts outpace fatigue
  for rocks ≳ 50 cm. **Molaro, Byrne & Le 2017, Icarus** [S] `molaro2017.txt`: lunar boulder stresses ~10 MPa at 1 m, weak ≤ 30 cm, buried
  boulders shielded; Paris constants cannot be generalised (Basilevsky's no > 4 m boulder past ~150 Ma needs n = 21). Delbo 2014 [2: Basilevsky 2015]:
  10 cm rocks on 1-au asteroids last 10³–10⁴ yr (disputed for the Moon by Basilevsky 2015).
- Cover against crater age (Mazrouei 2019 `RA = 0.33·(t/Ma)^−0.5`, settled) is the only body-scale calibration; Watkins 2019 JGR-P
  [S-abs]: few boulders remain past a few hundred Myr around < 1 km craters.

## Candidate amount law
One stock per place: the clasts' projected-area index Λ (m² of clast per m² of ground) for a size class D, cover `c = 1 − e^(−Λ)` (Boolean,
Shobe 2018; settled). Balance (Toy & Osterkamp 1999 form, Osterkamp 2006 eq 2): **`dΛ/dt = S − L·Λ`, `Λ(t) = (S/L)(1 − e^(−L·t))`**,
t = the landscape's own time since its ground was last made (the game holds it); `Λ* = S/L` once `L·t ≫ 1`.
- **Loss** `L = ε_b/D` (one clast thickness consumed at the exposed lowering rate: Osterkamp's 100 mm at 0.14 mm/yr ↔ 700 yr). On
  soil-mantled ground `ε_b = r·ε_s` with ε_s the game's soil production/erosion rate and **r ≈ 0.77 (0.6–0.95)**, named calibration:
  Lodes 2023, granitoid boulders vs soil, Chilean Coastal Cordillera, three climates.
- **Supply by exhumation** (derived here, not in a source): the lowering surface cuts the regolith's coarse clasts (volume fraction φ_c,
  the share of Sklar's weathered size distribution ≥ D after residence H/E, settled) at volume rate φ_c·ε_s; per area of footprint
  that is `S = φ_c·ε_s/D` (a plane section shows the volume fraction: Delesse's principle, NOT READ). Then **`Λ* = φ_c/r`** — size and
  rate cancel; the coarse fraction set by fracture spacing and weathering (Sklar, Verdian) and the boulder/soil lowering ratio decide
  the amount, the landscape's time decides whether it is reached (time scale D/(r·ε_s): 1 m at 10 m/Myr ≈ 130 kyr; 0.1 m ≈ 13 kyr).
- **Bare rock** (the game's bare share): supply `S = f_b·ε_rock/D` with ε_rock the game's rock lowering and f_b the share leaving as
  blocks (Skye basalt: ~0.7 rockfall / 0.3 granular, Hinchliffe & Ballantyne 1999 — one site; André: crystalline outcrops lose grains);
  loss by the outcrop rate (readings: Portenga by rock class and climate; Lodes bedrock 5–22 m/Myr). Above repose the supply goes to the
  talus (settled), where active aprons are fully covered (scree up to 70 % of slopes in the frost belt, Hales & Roering 2005).
- **Airless bodies**: S from crater ejecta (settled), `L = 1/τ(D)` with τ ≈ 100 Myr × (D/1 m) (Hörz 1975, Moon) shortened ~5×
  (Basilevsky 2013) and scaled per body by its impact flux and speed (Basilevsky 2015's ratios); thermal fatigue only for rocks under
  the diurnal skin depth (El Mir 2019, Paris C 3×10⁻⁴, n 3.84 from Carrara marble).
- **OPEN**: (1) r by rock kind and climate — one granite transect; Portenga/André give only class readings; frost (FCI) and Charles'
  humidity law give ranks, no rate. (2) ε_b falls with exposure age (Mushkin: 20 → < 1 mm/kyr in 60 kyr; 2026: exponential slowing) —
  `L = ε_b/D` constant is an interim. (3) f_b, the block share of rock lowering, per family. (4) loss by transport off the cell (soil
  creep carries clasts; Glade's block velocity not read) and by burial (dust accretion lifts stones: McFadden 1987). (5) root-throw
  supply in forests (p = 0.95 %/century at one site) and its mound geometry. (6) Delesse's principle and Glade & Anderson 2018's
  equations to read at source. (7) Mars: breakdown ~nil (0.01–1 nm/yr), so Λ is the supply history; no lawful k yet.
