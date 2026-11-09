# Temperate beds, rock under ice, the glacial epoch's history, troughs at 128 m: sources and a formulation (B208)

2026-11-07. A read-only research note for ruling B208 (*"Research those laws, bench"*). It follows
`glacial_fine_sources.md` (same folder), whose bench at the 16 m level made no U-shaped troughs on a 25 km square of the
home planet, even with the equilibrium line lowered for a glacial maximum. That bench measured three causes: (1) most high
ice is cold-based under the macro's bed rule, (2) on hard rock the steady glacial slope is barely gentler than the river's,
(3) the macro solve carves its 2.6 Myr glacial epoch with today's equilibrium line. This note answers the four questions
B208 asks: the temperate-bed law (A), the rock dependence under ice (B), the epoch's history (C), troughs at 128 m (D).

Marks: **[S]** sourced (full citation in §6). **[A]** my own arithmetic or inference from sourced numbers. **[C]** read from
this repository's code. **[Sa]** known only from an abstract or a secondary source that quotes it. Earth numbers are
measuring sticks, never targets.

---

## 0. The answers in brief

**A. The bed's temperature.** Conduction from the air's annual mean is the wrong surface condition for a glacier with
summer melt. In its accumulation zone the firn is warmed by refreezing meltwater: 1 g of refreezing water warms 160 g of
firn by 1 K, and two Alpine firn fields stand at 0 °C at 30 m under a −7 to −8 °C annual air (Cuffey & Paterson 2010,
ch. 9) [S]. A glacier is temperate when "the previous winter's cold wave" is eliminated by the end of summer [S]. Two
further heat sources sit at the bed: sliding friction `τ_b·u_b` (at 100 kPa it equals Earth's geothermal flux at
15–20 m/yr [S]) and deformation heat, which Robin (1955) treats as a basal flux [S]. Section 2.3 gives a closed-form rule
from what the game already holds:
- the firn temperature from the annual air plus the latent heat of Ohmura's melt;
- the ice's temperature carried down the tree as a tracer;
- the bed from Robin's steady profile with the geothermal flux plus `τ·ū`.

On the Alps the rule puts the lower limit of cold firn at 3 390–3 740 m against the measured 3 400–4 150 m [A, S], so
≥ 97 % of Alpine glaciers come out temperate [A]. On a dry, strongly seasonal body it lawfully leaves many beds cold.

**B. Rock under ice.** No published law gives glacial erosion as `k ∝ (T_shale/T)²`. Under ice, quarrying dominates on
hard rock, and it is controlled by the FRACTURE (joint) spacing, effective pressure (power 3), bed slope (power 2) and
sliding (power 1). Intact strength enters only through flaw statistics (Iverson 2012; Ugelvig et al. 2016) [Sa]. A hard,
closely jointed quartzite was plucked harder than a soft, massive sandstone under the same ice. "A particular rock type
cannot be predicted to be more susceptible to subglacial erosion than another" without the joint spacing (Krabbendam &
Glasser 2011) [S]. The macro's own ice cut reads no rock factor [C]. The bench's glacial slope divided by the river's
erodibility, and that alone makes the glacial slope on quartzite steeper than the hold [A]. **Recommended: drop the rock
factor from the glacial term (the macro's law, one law at both levels).**

**C. The epoch's history.** No published law gives a body's glacial-phase cooling from its obliquity, eccentricity and
year. Earth's own cycles come from orbital forcing amplified by ice-sheet and CO₂ feedbacks. The exoplanet models that try
need a secular orbital theory plus an energy-balance model with ice sheets (Spiegel et al. 2010; Deitrick et al. 2018)
[Sa], and the game states neither. **Recommended:** a NAMED Earth history, of the same kind as `GLACIAL_EPOCH_YR`. Use
Lisiecki & Raymo's (2005) δ¹⁸O stack as a glacial index `g(t)` (0 today, 1 at the LGM), scaled by Porter's (2001) 4.7 K
LGM cooling. Over the last 2.6 Myr the time-weighted `g` is 0.37. Today's climate (g < 0.125) holds 16 % of the time,
and LGM-like conditions (g ≥ 0.875) hold 3 % [A]. The steady form reads five climate states with these weights:
`Σ_k w_k·E_k(S) = U`.

**D. Troughs at 128 m.** Earth's glaciated valleys are 1.5–2.8 km wide ridge to ridge for 1–100 km² (Amerson et al. 2007),
with a form ratio of 0.1–0.45 and a cross-profile exponent b of 1.3–2.5 [S]. At 128 m that is 11–22 points across, so the
128 m level can carry the trough's U. Its flat floor (190–650 m with slopes under 5°, for b = 2–3) is 1.5–5 points across,
and the wall foot's break and the cliff bands need the 16 m level [A]. Section 5.4 gives the minimal 128 m formulation:
- five climate states;
- per state, the flux on the ice surface, the warm bed (A), the swath and the glacial slope without a rock factor (B);
- the time-weighted steady slope;
- tributaries on the time-weighted ice surface;
- walls at the rock mass's hold.

Three numbers per 128 m point cross to the 16 m level, server-side only.

---

## 1. What the bench and the code do [C]

- **The warm test** (`fine/refine.rs`, `fn glaciers`; and `solve.rs`, `fn ice_flow`):
  `air + (G/k)·H ≥ −β·H`, with `air` the annual mean at the ice surface of the point itself. That is conduction only:
  - no firn warming;
  - no friction or deformation heat;
  - no advection of the ice's temperature from its sources;
  - G = 0.065 W/m², k = 2.1 W/(m·K), β = 8.7 × 10⁻⁴ K/m.
- **The thickness** in the bench is the plastic sheet over the distance to the margin, `√(2τd/ρg)`. The macro uses the
  lesser of that and Nye's `τ/(ρgS)`.
- **The glacial slope** in the bench: `S_g = U·τ·w/(kₑ·ρg·q·k)`, with `k` the point's FLUVIAL erodibility (B202,
  `(T_shale/T)²`).
- **The macro's ice cut** is `kₑ·q/(w·H)` with **no rock factor** (`solve.rs` line 2833). The river law there reads the
  province's erodibility.
- **The river's slope** is `(U/(K_lp·k·Q))^(1/2.2)` (`JOINT_K_LP` = 2.2 × 10⁻⁹, `JOINT_N` = 2.2). It goes as
  `k^(−0.45)`. The glacial slope goes as `k^(−1)`, so the contrast hits the ice twice as hard.
- **The epoch** is 2.6 Myr at today's equilibrium line (ELA).
- **The climate words** the solve reads (`SolveWords`) carry single values for obliquity, eccentricity and year. Nothing
  states their variation over time.

---

## 2. A — The bed's temperature

### 2.1 What the textbook says (Cuffey & Paterson 2010, ch. 9, read in full) [S]

- **Four regimes.** (1) All the ice below the melting point. (2) Only the bed at the melting point. (3) A basal temperate
  layer. (4) All the ice temperate except a surface layer about 15 m thick. Regimes 1–2 are cold, 3 is polythermal, 4 is
  temperate. Different parts of one glacier can differ.
- **Firn warming by refreezing (§9.3).** "Refreezing of 1 g of water produces enough heat to raise the temperature of
  160 g of snow or firn by 1 °C (the ratio of the latent heat to the specific heat capacity is 160)."
  - On Greenland at 1 600 m, firn at 3–4 m warmed by 8 °C in 6 days as meltwater percolated.
  - At dry polar sites the 10 m firn equals the annual air within 2 °C, and is on average 0.7 °C colder (Table 9.3).
  - "Measurements at two glaciers in the Alps … found a 0 °C temperature at 30 m depth, even though the mean annual air
    temperature at both sites was −7 to −8 °C" (Hughes & Seligman 1939; Lliboutry 1963).
  - The warming fails in the ablation zone, where the water escapes. So polar glaciers can be colder near the surface in
    their ablation zones than in their accumulation zones (Table 9.4: firn −3 °C, ablation −7 to −10.5 °C).
- **The temperate criterion (§9.4.3).** "For a glacier to be temperate, the previous winter's cold wave must be eliminated
  by the end of summer. Refreezing of percolating meltwater can accomplish this rapidly in the accumulation zone." In the
  ablation zone it "depends largely on the amount of ablation relative to the depth of penetration of the cold wave, a
  function of winter temperatures and snowfall". "In many glaciers the ice likely remains below melting point in the
  region of slow ablation immediately below the equilibrium line."
- **Where temperate glaciers are.**
  - "a region with a maritime-temperate climate where intense summer melting follows heavy winter snowfalls."
  - Blue Glacier (48° N): the firn never fell below −2 °C, and the cold never passed 4 m (LaChapelle 1961).
  - The Alps' high accumulation zones are not temperate. On Mont Blanc the 15 m temperatures are −17 °C at 4 785 m and
    −7 °C at 3 960 m (Haeberli 1976). Ice is "probably temperate in the lower parts of major glaciers with high ablation
    rates".
  - Svalbard: temperate accumulation zones over cold ablation zones (Schytt 1969).
- **Seasonal penetration (Table 9.2).** A 1-year cycle falls to 5 % of its surface amplitude at **10.2 m**.
- **Steady profile with advection (§9.5.1.1, Robin 1955).** With the deformation heat "treated as a flux, additional to
  the geothermal flux, at the base" and `w = −ḃ·z/H`:
  `T_B − T_s = (G·H/k)·θ_B`, with `θ_B = √(π/(2λ))·erf(√(λ/2))` and `λ = ḃ·H/κ`.
  - Accumulation (downward flow) cools the bed: central Greenland `θ_B` = 0.27.
  - Ablation warms it: for ḃ = −0.5 m/yr and H = 400 m, `T_B − T_s` = 36 °C. "Most glaciers, even in the Arctic, tend to
    reach melting point at their bases in the ablation zone."
- **Horizontal advection (§9.5.1.2).** Ice from higher, colder ground carries its cold down-glacier. The surface warms
  "0.4 to 1 °C per 100 m drop", which makes a cold spot at mid-depth. Fast flow adds friction and deformation heat near
  the bed that "counteracts the cooling effect".
- **Heat sources (§9.7.1.1).**
  - Deformation: `S = Σ τ_jk·ε̇_jk`, concentrated in basal layers and shear margins.
  - Refreezing: `L·w_s·ρ_s·m_f/z_m` (eq. 9.34), spread over the water's penetration depth `z_m`.
  - **Sliding friction:** `q_b = u_b·τ_b` (eq. 9.35). "If τ_b = 100 kPa, this flux matches a typical geothermal flux for
    u_b in the range 15 to 20 m yr⁻¹. Slip rates of large glaciers commonly exceed this range."
  - Geothermal: 46 mW/m² on rocks over 1.7 Gyr old to 77 mW/m² under 250 Myr (Sclater et al. 1980).
- **Basal balance (eq. 9.38).** `ρ_i·L·ḃ_b = G + τ_b·u_b + k·(∂T/∂z)_B`. The maximum gradient at a melting bed is
  `B·ρ·g ≈ 7 × 10⁻⁴ °C/m` (B = 7.42 × 10⁻⁸ °C/Pa).

### 2.2 Measuring sticks for the bed rule

| Stick | Value | Source |
|---|---|---|
| Lower limit of cold firn, Swiss Alps | 3 400 m (north aspects) to 4 150 m (south) | Suter et al. 2001 [Sa] |
| Same, Mont Blanc and Monte Rosa | 3 500–4 100 m; simple regression 3 570 m (MB), 3 920 m (MR); cold–temperate transition 3 950 m (Grenzgletscher) to 4 050 m (Lys) | Suter & Hoelzle 2002 [S] |
| Jungfraufirn 3 400–3 600 m, Breithornplateau 3 800 m | "predominantly temperate" | Suter et al. 2001 [Sa] |
| Alpine glaciers with cold-firn areas | 120 (European inventory) | Suter et al. 2001 [Sa] |
| Glaciers in the Alps (RGI 6.0, region 11-01) | 3 892 | RGI Consortium 2017 [Sa] |
| ⇒ share of Alpine glaciers with any cold firn | about 3 % (120 / 3 892); even these have temperate tongues (C&P) | [A] |
| Firn warmer than the air in Greenland's percolation zone | often more than 10 K at 10 m | Humphrey et al. 2012 [Sa] |
| Erosion by thermal regime | basin erosion rates vary by three orders of magnitude from Patagonia to the Antarctic Peninsula; "climate and the glacier thermal regime control erosion rates more than do extent of ice cover, ice flux or sliding speeds" | Koppes et al. 2015 [Sa] |

### 2.3 The rule, per point, from what the game holds

Inputs, all held by the planet's shard [C]:
- the annual-mean air at the ice surface, `T̄(z)`;
- the ablation-season air, `T_s(z) = T_E(P) − Γ·(z − ELA)`, with `T_E` Ohmura's summer temperature for the point's rain;
- the seasonal warmth `A = T_s − T̄` (the climate law's own amplitude);
- the balance, the ice flux `q`, the width `w`, the thickness `H`.

1. **Melt in the accumulation zone.** Ohmura's curve is the annual ablation that balances a glacier at summer temperature
   `T_s`. Read as an ablation law it gives `M(T_s) = 645 + 296·T_s + 9·T_s²` mm w.e./yr, zero below its root at
   **−2.35 °C** [A, reading Ohmura et al. 1992]. The game already holds this curve.
2. **The firn temperature** (the 10–15 m temperature, below the seasonal wave). The refrozen melt's heat is shared by the
   firn the annual cycle reaches:
   `T_firn = min(T_melt, T̄ + (L/c)·M/(ρ̄_f·z₅))`.
   - `L/c` = 159 K (C&P).
   - `z₅` = 10.2 m (C&P Table 9.2).
   - `ρ̄_f` = 550 kg/m³ is a MARKED firn calibration [A].
   - So **28.3 K per metre w.e. of refrozen melt** [A].
   - Below the melt root, `T_firn = T̄` (dry firn; C&P Table 9.3 says within 2 K).
   - This has the form of Reeh's (1991) parameterisation, which sets the surface temperature from the annual air and the
     melt rate [Sa]. Its coefficient was not reached.
3. **The ice's temperature carried down the tree.** Each accumulation point adds `b·area·T_firn`, carried with the ice
   flux `b·area`. The ice at a point holds the flux-weighted mean of its sources, `T_ice`. That is the steady advection of
   C&P §9.5.1.2 without conduction on the way [A]. Where `T_ice` reaches 0 the ice is temperate and stays so (its water
   content, C&P §9.4.2).
4. **The bed.** `T_bed = T_ice + (G + Φ)·H·θ_B/k ≥ −β·H`.
   - `Φ = τ·ū` is the dissipation: friction plus basal deformation as one basal flux, C&P eq. 9.35 and Robin's
     assumption 3. Here `τ` is the macro's plastic 100 kPa and `ū = q/(w·H)` is the glacier's own speed [A].
   - `θ_B` is Robin's factor with `λ = ḃ·H/κ` in the accumulation zone (κ = 34.4 m²/yr). It is 1 in the ablation zone, a
     cold-side bound, since upward flow warms the bed (C&P).
   - Everything is closed form under the float fence: one `erf`, one square root, one tracer accumulate that reuses the
     tree the ice flux already walks.

**Constants.**

| Constant | Value | Source |
|---|---|---|
| L (latent heat of fusion) | 333.5 kJ/kg | C&P Table 9.1 [S] |
| c (ice, 0 °C) | 2 097 J/(kg·K) | C&P Table 9.1 [S] |
| k (ice, 0 °C) | 2.10 W/(m·K) (game: 2.1) | C&P Table 9.1 [S] |
| κ (ice, 0 °C) | 1.09 × 10⁻⁶ m²/s | C&P Table 9.1 [S] |
| z₅, the annual wave's 5 % depth | 10.2 m | C&P Table 9.2 [S] |
| ρ̄_f, mean firn density over z₅ | 550 kg/m³ | MARKED calibration [A] |
| G | 0.065 W/m² (game, Pollack 1993); 46–77 by crust age | C&P [S] |
| τ (plastic basal stress) | 100 kPa (game, Nye/Paterson) | [C] |
| β (pressure melting) | 8.7 × 10⁻⁴ K/m (game); 7 × 10⁻⁴ (C&P, pure ice) | [S] |
| Ohmura's curve, read as ablation | `645 + 296T + 9T²` mm w.e./yr, zero under −2.35 °C | Ohmura et al. 1992 [S]; the reading [A] |

### 2.4 Worked numbers [A]

All runs use Γ = 6.5 K/km.

**Firn by height over the ELA.**

| Climate | T̄ at the ELA | Temperate firn up to | Firn at ELA + 1 000 m |
|---|---|---|---|
| Alps, wet side (P 2 000 mm, T_E 4.07 °C, A 8.5 K, ELA 2 950 m) | −4.4 °C | ELA + 792 m = **3 742 m** | −10.9 °C |
| Alps, dry side (P 1 200 mm, T_E 1.78 °C) | −6.7 °C | ELA + 439 m = **3 389 m** | — |
| Home planet, equator (P 423 mm, T_E −0.77 °C, A = 0) | −0.8 °C | ELA + 199 m | −7.3 °C |
| Home planet, A = 5 K (P 423) | −5.8 °C | ELA + 109 m | −12.3 °C |
| Home planet, A = 10 K (P 423) | −10.8 °C | ELA + 21 m | −17.3 °C |
| Home planet, wet range, A = 5 K (P 1 500) | −2.3 °C | ELA + 638 m | −8.8 °C |

- **Against the Alps.**
  - The rule's limits of 3 389–3 742 m sit inside the measured 3 400–4 150 m.
  - At Jungfraujoch (3 580 m) the rule gives T̄ −8.5 °C (measured −7.9) and 636 mm of melt, so temperate. Suter calls
    the Jungfraufirn "predominantly temperate"; C&P report 0 °C under a −7 to −8 °C air.
  - At 4 785 m it gives −16.4 °C against the measured −17 °C (dry firn).
  - At 3 960 m it gives −11 °C against the measured −7 °C. **The rule is 4 K too cold just above the melt root**, because
    Ohmura's curve cuts melt off sharply at −2.35 °C where real summers still melt on warm days.
- **Flux-weighted source temperature.** For a catchment of uniform area from the ELA to ELA + 1 200 m, under Egholm's
  linear accumulation:
  - Alps wet −5.1 °C, Alps dry −10.1 °C;
  - home equator −5.0 °C, home A = 5 K −9.9 °C, home A = 10 K −14.9 °C, home wet range −4.0 °C.

  These are strongly weighted toward the high cold ground. Egholm's accumulation grows without limit with height, while
  real Alpine hypsometry and precipitation peak near the ELA, so this weighting is pessimistic (risk 2).

**The minimum ice thickness for a warm bed.** u = 10 m/yr, b = 0.3 m/yr (Φ = 0.032 W/m²):

| T_ice | Conduction only (today) | + dissipation Φ | + Robin's advection | Both |
|---|---:|---:|---:|---:|
| −1 °C | 32 m | 22 m | 33 m | 22 m |
| −3 °C | 95 m | 64 m | 109 m | 71 m |
| −5 °C | 158 m | 107 m | 203 m | 126 m |
| −10 °C | 315 m | 214 m | 556 m | 308 m |
| −15 °C | 472 m | 320 m | 1 141 m | 579 m |

At u = 30 m/yr (Φ = 0.095 W/m²), a 300 m trunk fed at −10 °C is warm (T_bed +5.8 °C).

**Readings.**

- **Alps.** Sources at about −5 °C, valley trunks 200–900 m thick, flow 50–200 m/yr (Φ 0.16–0.6 W/m²): the beds are
  warm. Thin high ice on the summits (Mont Blanc, Monte Rosa) is cold. This agrees with the stick (§2.2).
- **Svalbard type.** Firn −3 °C (C&P Table 9.4). H = 150 m gives T_bed +2.7 °C, warm. H = 50 m gives −1.2 °C, cold.
  That is polythermal for large glaciers and cold for small ones, as observed (C&P; Schytt 1969).
- **The home planet** is dry (land 423 mm/yr) and, away from the equator, strongly seasonal (B100, B148).
  - The rule makes only a band 20–200 m over the ELA temperate on dry ranges. On wet windward ranges the band is about
    600 m.
  - Trunks thicker than about 130 m (equator) or 300 m (A = 10 K) still reach the melting point through Φ.
  - Cirques and thin high ice stay cold. That is lawful: Earth's dry, continental glaciers behave the same way (C&P).
- **Uniform cooling does not change the regime relative to the ELA.** A uniform ΔT lowers the ELA by ΔT/Γ and moves T̄
  and T_s at every height over it equally. With the same P and A, the firn's temperature at a given height over the ELA is
  unchanged [A]. That is why the bench's glacial-maximum run kept its cold share. A colder epoch helps the bed only through
  bigger catchments, thicker ice and faster flow.

### 2.5 Recommended for the game (A)

1. Replace the warm test at both levels (the macro's `ice_flow` and the bench's `glaciers`) with §2.3's four steps. They
   need no new data and cross nothing (the planet's shard holds every input).
2. Count the warm share FLUX-WEIGHTED on the bench (trunk points), not per iced point. The 10–40 % of the first bench
   counted every thin hillside patch.
3. Bench three variants: today's rule; + Φ; + Φ + firn + tracer + Robin. Read the warm share by flux, the cold-firn line's
   height over the ELA, and the Alps-like stick (a wet, seasonal Earth-words charter: the cold-firn line should lie
   400–1 200 m over the ELA).

**Risks.**
1. The melt cut-off at −2.35 °C makes the firn too cold just above it, 4 K at Mont Blanc's 3 960 m. A degree-day melt with
   a daily scatter (Reeh 1991's σ ≈ 4.5–5 K) would soften it, but adds a calibration. Bench first.
2. The flux weighting reads Egholm's accumulation (0.1 m/yr/K, rising without limit). The earlier note found Egholm's
   gradients 3–13× under Norway's measured ones (`glacial_fine_sources.md` §1.1, still to check against Egholm's methods).
   Both change `T_ice` and `ū`.
3. `ρ̄_f·z₅` is one marked calibration. Its error moves the cold-firn line by about ±100 m.
4. Robin's factor assumes a steady, slab-like column. Valley glaciers with strong horizontal advection deviate (C&P
   §9.5.1.2).
5. On the home planet the lawful answer may still be "mostly cold-based, outside wet ranges and thick trunks". Then
   troughs form only there, which is a reading, not a defect.

---

## 3. B — How glacial erosion depends on the rock

### 3.1 The processes and their rock laws

| Process | Law | Rock enters through | Source |
|---|---|---|---|
| Abrasion | `A = α·C·F_n·u_p^l` | α: "erodibility … relates to clast angularity and the hardness contrast with the bed" | Hallet 1979 [S], as restated by Hansen et al. 2023 [S] |
| Abrasion, measured | abraded volume ∝ basal power: `A = K·C·τ_r·u_s` | **K = 1.6 × 10⁻¹⁰ Pa⁻¹** (limestone, very angular granite clasts) vs **5.8 × 10⁻¹² Pa⁻¹** (marble, subrounded till clasts): 28×, mostly clast angularity. "On the order of 10⁻¹² to 10⁻¹⁰ Pa⁻¹ … depending on lithology". About 1 % of basal power goes to abrasion | Hansen et al. 2023 (lab) [S] |
| Quarrying (plucking) | crack growth on the lee of bed steps where ice separates from the bed | bedrock strength heterogeneity as a Weibull distribution ("larger rock bodies have lower strengths"). Fitted rule: erosion ∝ `u_s¹·S_bed²·N³`, "in addition to the strong influence of bedrock fracture-density" | Iverson 2012 [Sa]; Ugelvig, Egholm & Iverson 2014/2016 abstracts [S] |
| Quarrying, in the field | quarried faces follow the pre-existing joints, independent of ice flow, in limestone, granite and schist. Crack growth is confined to small rock bridges between joints | joints | Hooyer, Cohen & Iverson 2012 [Sa] |

### 3.2 What the field says about rock contrast

- **Krabbendam & Glasser 2011, NW Scotland** [S], the same warm-based ice over two rocks:
  - Cambrian quartzite: Schmidt R ≈ 60 (hard), beds 0.16 m, joints 0.29 m, blocks ≈ 0.013 m³. It was **plucked**:
    angular forms, abundant plucked lee faces.
  - Torridon sandstone: R ≈ 45 (soft), beds 1.4 m, joints 2.6 m, blocks ≈ 9 m³. It was **abraded**: smooth whalebacks.
  - Conclusion: "a particular rock type cannot be predicted to be more susceptible to subglacial erosion than another …
    without taking local variations in joint spacing into account". Joint spacing can vary by 1–2 orders of magnitude
    within one gneiss (Beacom et al. 2001, via the paper).
- **Dühnforth et al. 2010, Sierra Nevada granodiorite** [Sa]:
  - close joint spacing gave faster, deeper erosion by quarrying;
  - widely spaced fractures left abrasion only, with low rates (one site: 2.7 m mean spacing, under 2–3 m eroded in the
    last cycle).
- **Valley form.** Rock-mass strength (joints) controls the cross-profile, and intact strength "showed little
  relationship" (Augustinus 1992, 1995 [Sa], via the earlier note). East Greenland fjords are wider in soft sedimentary
  rocks. A quarrying law predicts this; an abrasion law does not (Bernard et al. 2021) [Sa].

**Against rivers** [A from S]:
- Sklar & Dietrich 2001 give `E ∝ T⁻²` in an abrasion mill. With the game's tensile strengths [C] the contrast against
  shale is granite (10 MPa) 11×, basalt (12) 16×, quartzite (15) 25×, sandstone (5) 2.8×.
- Under ice no law gives a T exponent. The measured controls are the joint spacing and the clast-to-bed hardness
  contrast. Krabbendam & Glasser's pair reverses the intact-strength order.

### 3.3 Why the bench's floors stayed steep on hard rock [A]

Take the earlier note's 10 km² valley glacier (q = 2.6 × 10⁶ m³/yr, w = 795 m, U = 1 mm/yr). There the glacial slope with
no rock factor is 0.034 and the river's slope on shale is 0.245. The hold is tan 35° = 0.70.

| Rock (game k) | River slope `∝ k^(−0.45)` | Glacial slope, bench (`/k`) | Glacial slope, macro's law (no k) |
|---|---|---|---|
| shale (1) | 0.245 | 0.034 | 0.034 |
| sandstone (0.36) | 0.39 | 0.094 | 0.034 |
| granite (0.09) | 0.73 → held at 0.70 | 0.38 (21°) | 0.034 (1.9°) |
| quartzite (0.04) | 1.06 → held at 0.70 | 0.85, over the hold: **no glacial form at all** | 0.034 |

So cause 2 is the bench's own assumption (`glacial_fine_sources.md` §5.1 step 6, marked as an assumption there). It is not
the macro's law, and no source supports it.

### 3.4 Recommended for the game (B)

1. **The glacial term reads no rock factor**, as the macro's `ice_flow` already does: `kₑ` is Egholm's calibration on
   mixed crystalline Alpine and Andean ranges [C]. One law at both levels. The rock still acts on the trough through:
   - the walls (the rock mass's hold by family, B207 item 1);
   - the interglacial fluvial term, which keeps `k`;
   - the fitted U, which still keeps each node's mean.
2. **Register, do not build:** quarrying's fracture-density control. The game holds a joint spacing only in layered rock
   (≈ the bed's thickness, ratio 0.8–1.2; `rock_mass_strength_sources.md` §5). No published exponent ties quarrying's rate
   to spacing. Iverson's and Ugelvig's rule states the dependence as "strong" without a closed form in what was reached.
   A bench variant `k_g ∝ (s_ref/s)` would be a knob, not a law.

**Risks.**
- With no rock factor, a soft shale belt and a massive granite erode alike under ice. The Greenland fjords (wider in soft
  rock) say this is not quite so.
- The rock-mass walls carry the visible difference: shale walls fall gentle past 190 m, crystalline walls stand at 60° to
  160 m. That is the larger part of the look.

---

## 4. C — The glacial epoch's history

### 4.1 Is there a law from the orbit words? No.

- Earth's glacial cycles are orbitally paced: obliquity at 41 kyr before about 1.25 Ma, about 100 kyr after 0.7 Ma
  (Spagnolo et al. 2022 [S]). The amplitude comes from feedbacks (ice sheets, CO₂).
- The LGM's global cooling is 6.1 °C (95 %: 5.7–6.5) (Tierney et al. 2020) [Sa]. Tropical snowlines give 4.7 ± 0.8 K
  (Porter 2001) [S, via the earlier note].
- The exoplanet "Milankovitch" models need two things: the body's secular orbital and obliquity variations, from a
  dynamical theory of the whole system, and an energy-balance model with ice sheets. They find the response strongly
  model-dependent: ice sheets turn obliquity swings into snowball states (Deitrick et al. 2018 [Sa]; Spiegel et al. 2010
  [Sa]).
- The game's solve words carry one obliquity, one eccentricity and one year [C]. So no closed form exists, and building
  the dynamical route is a project of its own, outside these laws.
- **This is an unrecoverable history (T9), stated as a named Earth history**, like `GLACIAL_EPOCH_YR` already is.

### 4.2 The named history: Lisiecki & Raymo's stack as a glacial index [A]

Data: LR04 benthic δ¹⁸O (Lisiecki & Raymo 2005; `LR04stack.txt`, 2 115 records).
- Index: `g(t) = (δ − δ_H)/(δ_LGM − δ_H)`, with δ_H = 3.290 ‰ (0–8 ka mean) and δ_LGM = 4.952 ‰ (18–22 ka mean).
- Time-weighted by the record's spacing: 1 kyr to 600 ka, 2 kyr to 1.5 Ma, 2.5 kyr beyond.

| Window | Mean g | f(g ≥ 0.25) | f(g ≥ 0.5) | f(g ≥ 0.75) | f(g ≥ 1.0) |
|---|---:|---:|---:|---:|---:|
| 0–2.6 Ma (the game's epoch) | **0.371** | 0.643 | 0.286 | 0.078 | 0.008 |
| 0–0.8 Ma (post-MPT) | 0.529 | 0.834 | 0.547 | 0.226 | 0.028 |
| 1.2–2.6 Ma (pre-MPT) | 0.263 | 0.492 | 0.117 | 0.000 | 0.000 |

**Five climate states** (the bins' centres g = 0, ¼, ½, ¾, 1) and their weights w_k:

| State g | ΔT (with 4.7 K at g = 1) | ELA lowered at Γ 6.5 K/km | w_k, 0–2.6 Ma | w_k, 0–0.8 Ma |
|---|---:|---:|---:|---:|
| 0 (g < 0.125, today) | 0 | 0 m | 0.158 | 0.076 |
| ¼ | 1.18 K | 181 m | 0.393 | 0.217 |
| ½ | 2.35 K | 362 m | 0.287 | 0.295 |
| ¾ | 3.53 K | 542 m | 0.132 | 0.311 |
| 1 (LGM-like) | 4.70 K | 723 m | 0.031 | 0.100 |

**Checks.**
- Spagnolo et al. 2022 give the Quaternary mean δ¹⁸O as 3.97 ‰ (post-MPT 4.16, pre-MPT 3.73) [S]. In this index that is
  g = 0.41 / 0.52 / 0.27. They averaged the samples unweighted, which leans toward the densely sampled recent part.
- Porter 1989's "average" glacial conditions put the snowline about 500 m down, "roughly half" of the LGM's, last met in
  the Younger Dryas [S]. The index's post-MPT mean of 0.53 matches.
- The macro today uses g = 0 for the whole epoch. **That holds for 16 % of the epoch** (8 % post-MPT).
- At 4.7 K, the epoch's mean ELA is 269 m lower than today's (383 m post-MPT).

### 4.3 How the steady form reads it

At each point the climate states fall into three groups: the point is under warm ice (glacial erosion `E_g,k`), under cold
ice (no erosion), or ice-free (the river's `E_f`). The steady slope solves

    Σ_{k warm} w_k · E_g,k(S)  +  (Σ_{k ice-free} w_k) · E_f(S)  =  U

`E_g,k = kₑ·ρg·q_k·S/(τ·w_k)` is linear in S, and `E_f = K_lp·k·Q·S^2.2`. The sum rises monotonically, so one Newton
root or a bisection finds S, deterministically.

- **Where it is valid.** The time weighting holds where the landscape responds slowly compared with a 41–100 kyr cycle.
  Prasicek et al. 2015 [S]: the U → V conversion takes 1/7–1/4 of the relief turnover time (200–350 kyr at about
  0.6 mm/yr), and a full conversion needs uplift above about 6 mm/yr. At the game's macro rates the forms persist [A].
- **The occupancy needed.** A U needs 10⁴–10⁵ yr of continuous ice (Harbor 1992; Harbor et al. 1988), and 400–600 kyr of
  integrated glacial occupancy in New Zealand (Brook et al. 2006, 2008; via Munro-Stasiuk et al. 2013) [S].
  - **Example [A]:** a point 360 m below today's ELA is under ice in states ½, ¾ and 1: f = 0.45 of 2.6 Myr, about
    1.2 Myr. That passes both thresholds.
- **The macro.** For the same convergence gate (B39/B47), the macro's ice cut should read the same five weights: an ice
  pass per state and a cut of `Σ w_k·rate_k`. Stepping the LR04 series itself (1 490 numbers to 2.6 Ma) is the transient
  alternative, but it puts the cut's timing into the gate. Both are a generator change, and every first solve again.

### 4.4 Recommended for the game (C)

1. A named Earth history with two named inputs:
   - the five weights (0–2.6 Ma row);
   - ΔT_LGM = 4.7 K (Porter 2001; Tierney et al.'s 6.1 K global mean is the alternative reading).

   It applies to every body with air and water. The ELA law reads `T − g_k·ΔT_LGM` with the body's own Γ, rain and season.
2. The macro reads the same five states. The 128 m and 16 m steady forms read them as in §4.3.

**Risks.**
- It is Earth's history on a body with a 55° tilt and its own orbit. B41 ("never Earth" for laws) allows a named history
  only where no law exists. That is the case here, but the owner's word is owed.
- The cooling acts only on temperature. Glacial climates were also drier, which raises ELAs (not modelled).
- Using δ¹⁸O as a temperature index assumes a linear map. δ¹⁸O carries ice volume and deep-water temperature, and lags
  mountain glaciers by thousands of years.
- Five bins blur the 3 % LGM tail. More bins cost one ice pass each.

---

## 5. D — Troughs at 128 m

### 5.1 Earth's troughs (measuring sticks)

| Measure | Value | Source |
|---|---|---|
| Ridge-to-ridge valley width, glaciated vs fluvial (A in km²) | `W_g = 1480·A^0.14`, `W_f = 1060·A^0.14` m (Idaho); Olympics `W_g = 1690·A^0.21`, `W_f = 1260·A^0.21` | Amerson et al. 2007 [S] |
| Local relief (floor to mean ridgeline) | `R_g = 305·A^0.20`, `R_f = 230·A^0.15` m (Idaho); Olympics `R_g = 470·A^0.17`, `R_f = 360·A^0.14` | Amerson et al. 2007 [S] |
| Cross-section area | glaciated about 80 % greater at the same A | Amerson et al. 2007 [S] |
| Form ratio, depth/width | 0.1–0.45 measured (Li et al. 2001; Benn & Evans 2010); under 0.02 for ice-sheet troughs in NE Tibet | Munro-Stasiuk, Heyman & Harbor 2013 [S] |
| Cross-profile exponent b in `y = a·x^b` | Tian Shan 1.027–3.503, mostly 1.3–2.5; tributaries have larger form ratios than main valleys | Li et al. 2001 via Seddik et al. 2009 [S] |
| | 1.5–2.0, rising with erosion (2.0–2.2 in a Swedish valley) | Graf 1970 [Sa] |
| | glaciality (mean flank b) 1.28 fluvial, 1.4–1.54 glacial | Prasicek et al. 2015 [S] |
| Large samples | 21 412 valleys: "more intense and prolonged glaciation yields large, wide parabolic valley cross-sections" | Coles 2014 [Sa] |
| Trough sizes | "from hundred-meter scale troughs in mountain regions to the largest fjords" (hundreds of km long, thousands of m deep) | Munro-Stasiuk et al. 2013 [S] |
| Wall angle | about 45° (iSOSIA); the glaciated Culmann envelope 300 kPa/25° (78° at 100 m, 52° at 300 m) | earlier note §2.5 [S/A] |
| The flat floors | much of the iconic flatness is FILL. Yosemite holds about 500–600 m of lake and glacial sediment over its bedrock floor | Gutenberg et al. 1956, via NPS [Sa] |

**Readings [A].** At 1 / 10 / 100 km², Idaho's glaciated valleys are:

| A | Width | Relief | Form ratio | Points across at 128 m |
|---|---:|---:|---:|---:|
| 1 km² | 1 480 m | 305 m | 0.21 | 11.6 |
| 10 km² | 2 040 m | 483 m | 0.24 | 16 |
| 100 km² | 2 810 m | 763 m | 0.27 | 22 |

For the 10 km² trough, by exponent b:

| b | Rim slope | Floor width (slope under 5°) |
|---|---|---|
| 1.5 | 35° | — |
| 2 | 43° | 190 m |
| 3 | 55° | 510 m |

The 100 km² trough has a 650 m floor at b = 3.

### 5.2 Can a 128 m grid carry the U? [A]

- **The U's body: yes.** 11–22 points span the valley, and the parabola's slope changes about 0.12 per point at b = 2.
- **The floor: at the limit.**
  - A floor under 5° spans 1.5–5 points: about 1.5 at b = 2 for 10 km², up to 5 at b = 3 for 100 km².
  - The irregular Poisson points blur the wall foot by ±64 m.
  - A tributary glacier's own swath (Liebl's width: 366 m at 2 × 10⁵ m³/yr) is 3 points.
- **Below the grid: the 16 m level.** The flat floor's edge, the break at the wall foot, cliff bands of tens of metres
  (the rock mass's hold) and the hanging steps' faces.

### 5.3 What makes a trough in a steady solve

- Hergarten 2021 and Liebl et al. 2023 make it with a swath: every point within w/2 of a glacier's flow line takes that
  line's ice flux. The floor flattens because the flux is large and the glacial slope ∝ `q^(−0.7)`.
- With finite thickness, tributaries hang on the trunk's ice surface.
- OpenLEM troughs incise about 350 m, and widen "entirely during the first 25 ka" (earlier note §2.2).

### 5.4 Recommended minimal formulation for the 128 m steady solve

Each pass, in tiles with any ice in any state, the solve runs these steps, reusing the tree, the accumulate and the
multi-source walk the bench already has [C]:

1. **For each climate state k** (five, §4.2):
   - the ELA lowered by `g_k·ΔT_LGM/Γ`;
   - the balance on the ICE SURFACE (bed + H), as the bench does;
   - the ice flux `q_k` down the tree;
   - the thickness `H_k`, the lesser of Nye on the ice-surface slope and the sheet, as the macro does.
2. **The warm bed per state** by §2.3. The firn tracer is computed per state, since T̄ shifts with ΔT.
3. **The swath per state.** `w_k = c_w·q_k^0.3`, Bahr's exponent. The prefactor `c_w` is still uncalibrated; bench it
   against Amerson's widths. Every point within `w_k/2` of a warm glacier point takes its `q_k`.
4. **The slope.** Each point solves §4.3's time-weighted equation, with the glacial term carrying **no rock factor** (§3.4).
   It is held at the rock mass's hold (B207 item 1), with Barton & Shen's `H_t` as the carved wall's ceiling.
5. **Hanging tributaries.** A point outside the swath whose receiver is inside one stands over
   `h_r + Σ_k w_k·H_k(r)·[r in a warm swath_k]`, the time-weighted ice surface [A, Hergarten 2021 §6 weighted].
6. **The node means stay the macro's.** The fitted U per node is unchanged.

**Nested swaths.** The rare wide LGM swaths and the frequent narrower ones overlap. In the time-weighted form that should
give trough shoulders: a valley within a valley, as Alpine troughs show. That is a bench reading to check, not a claim [A].

**What crosses to the 16 m level** (server-side, the shard's store; the client still reads finished heights, so no SL6):

| Per 128 m point | Meaning | Size |
|---|---|---|
| `G_eff = Σ_{k warm} w_k·kₑ·ρg·q_k/(τ·w_k)` | the linear glacial coefficient, `E_g = G_eff·S` | 1 word |
| `f_free = Σ_{k ice-free} w_k` | the fluvial weight | 1 byte |
| `Ĥ = Σ_k w_k·H_k` (in warm swaths) | the time-weighted ice surface over the bed, for hanging tributaries | 1 word |

The 16 m level interpolates the three numbers and solves the same equation with its own detail finer than 128 m (B96,
B179 Q4): the swath edge sharpened, the wall at the rock's hold at 16 m, the cliff bands. It does not re-solve glaciers.

**Cost [A].** Five ice passes (accumulate, tracer, walk) per steady pass, only in tiles that hold ice in some state. The
LGM state's ice reaches 723 m below today's ELA, so more tiles than today's 0.09 % of the home planet's land. That share is
a bench reading.

### 5.5 Risks to believability (D)

1. **Bedrock parabolas, not flat floors.** Earth's flattest trough floors are partly sediment fill (Yosemite 500–600 m).
   Without a fill law, the game's floors read as parabolic V–U shapes. The overdeepenings become closed hollows. The
   lake/delta law (B118–B122) could fill them, but its records are the 8 km world's. Count the hollows on the bench.
2. **Cold-based plateaus stay untouched** (lawful: Sugden 1978, via the earlier note). If most home-planet ice is cold
   (§2.4), troughs appear only on wet ranges and thick trunks.
3. **Swath edges at 128 m step by one point.** Read the walls from the side (B93), and let the 16 m level carry the break.
4. **Fjords.** Points under the sea stand at their base, so troughs stop at the coast (the earlier note's risk 6).
5. **`c_w` is still uncalibrated.** It sets the floor's width; Amerson's widths are ridge to ridge, wider than the ice.
6. **The balance gradients** (§2.5 risk 2) set `q`, and so `w` and `S_g`.

### 5.6 Bench plan (128 m first, B208)

1. The same 25 km square, plus a wet-range stand and an Earth DEM tile (Alps or Yosemite, from the B79 set).
2. Four variants:
   - today;
   - + the warm-bed law (A);
   - + no rock factor (B);
   - + the five states (C).
3. Readings:
   - the flux-weighted warm share;
   - the glaciality b and the form ratio (against 1.3–2.5 and 0.1–0.45);
   - floor width over valley width;
   - the wall-angle distribution and the tallest wall;
   - the hanging steps;
   - closed hollows;
   - cold-ice plateau share;
   - cost per tile.
4. Side views at each stand, and the owner's look before any world change.

---

## 6. Sources

New in this note:

- Amerson, B.E., Montgomery, D.R., Meyer, G. (2007). Relative size of fluvial and glaciated valleys in central Idaho.
  *Geomorphology* 93, 537–547. https://doi.org/10.1016/j.geomorph.2007.04.001 (read: widths, relief, cross-section laws,
  Table 1; width = the cross-section line between ridgelines)
- Bernard, M., Steer, P., Gallagher, K., Egholm, D.L. (2021). The impact of lithology on fjord morphology. *GRL* 48,
  e2021GL093101. https://doi.org/10.1029/2021GL093101 [Sa]
- Coles, R.J. (2014). *The cross-sectional characteristics of glacial valleys and their spatial variability.* PhD thesis,
  University of Sheffield. https://etheses.whiterose.ac.uk/5452/ [Sa]
- Cuffey, K.M., Paterson, W.S.B. (2010). *The Physics of Glaciers*, 4th ed., ch. 9, Temperatures in Ice Masses.
  Elsevier. https://doi.org/10.1016/B978-0-12-369461-4.00009-0 ; text at https://sseh.uchicago.edu/doc/cuffey_ch_9.pdf
  (read in full). Within it: Robin 1955; Haeberli 1976; Hughes & Seligman 1939; Lliboutry 1963; LaChapelle 1961; Schytt
  1969; Paterson 1971; Sclater et al. 1980.
- Deitrick, R., Barnes, R., Bitz, C., et al. (2018). Exo-Milankovitch cycles. II. Climates of G-dwarf planets in
  dynamically hot systems. *Astronomical Journal*. https://doi.org/10.3847/1538-3881/aac214 [Sa]
- Dühnforth, M., Anderson, R.S., Ward, D., Stock, G.M. (2010). Bedrock fracture control of glacial erosion processes and
  rates. *Geology* 38, 423–426. [Sa: EGU 2010 abstract; Krabbendam & Glasser 2011; GSA Today 24(11)]
- Gutenberg, B., Buwalda, J.P., Sharp, R.P. (1956). Seismic explorations on the floor of Yosemite Valley. *GSA Bulletin*
  67. [Sa: https://www.nps.gov/parkhistory/online_books/science/op5/sec2.htm]
- Hallet, B. (1979). A theoretical model of glacial abrasion. *J. Glaciol.* 23(89), 39–50.
  https://doi.org/10.3189/S0022143000029725 [Sa, via Hansen et al. 2023]
- Hallet, B. (1996). Glacial quarrying: a simple theoretical model. *Ann. Glaciol.* 22, 1–8. [not read]
- Hansen, D.D., Brooks, J.P., Zoet, L.K., Stevens, N.T., Smith, L., Bate, C.E., Jahnke, B.J. (2023). A power-based
  abrasion law for use in landscape evolution models. *Geology*. https://doi.org/10.1130/G50673.1 (read)
- Hooyer, T.S., Cohen, D., Iverson, N.R. (2012). Control of glacial quarrying by bedrock joints. *Geomorphology* 153–154,
  91–101. https://doi.org/10.1016/j.geomorph.2012.02.012 [Sa]
- Humphrey, N.F., Harper, J.T., Pfeffer, W.T. (2012). Thermal tracking of meltwater retention in Greenland's
  accumulation area. *JGR Earth Surface* 117, F01010. [Sa: "more than 10 °C warmer than the mean annual air temperature"]
- Iverson, N.R. (2012). A theory of glacial quarrying for landscape evolution models. *Geology* 40(8), 679–682. [Sa]
- Janssens, I., Huybrechts, P. (2000). The treatment of meltwater retention in mass-balance parameterizations of the
  Greenland ice sheet. *Ann. Glaciol.* 31, 133–140. [Sa: the simple treatments miss retention's large spatial variation]
- Koppes, M., Hallet, B., Rignot, E., Mouginot, J., Wellner, J.S., Boldt, K. (2015). Observed latitudinal variations in
  erosion as a function of glacier dynamics. *Nature* 526, 100–103. https://doi.org/10.1038/nature15385 [Sa]
- Krabbendam, M., Glasser, N.F. (2011). Glacial erosion and bedrock properties in NW Scotland: abrasion and plucking,
  hardness and joint spacing. *Geomorphology* 130, 374–383. https://doi.org/10.1016/j.geomorph.2011.04.022 (read,
  manuscript at https://nora.nerc.ac.uk/id/eprint/14105/)
- Lisiecki, L.E., Raymo, M.E. (2005). A Pliocene-Pleistocene stack of 57 globally distributed benthic δ¹⁸O records.
  *Paleoceanography* 20, PA1003. https://doi.org/10.1029/2004PA001071 ; data https://lorraine-lisiecki.com/LR04stack.txt
  (read; the index and weights computed here)
- Munro-Stasiuk, M.J., Heyman, J., Harbor, J. (2013). Erosional features. *Treatise on Geomorphology* vol. 8, 83–99.
  https://doi.org/10.1016/B978-0-12-374739-6.00197-4 (read: form ratio 0.1–0.45, Harbor's times, Brook's occupancy)
- Ohmura, A., Kasser, P., Funk, M. (1992). Climate at the equilibrium line of glaciers. *J. Glaciol.* 38, 397–411.
  https://doi.org/10.1017/S0022143000002276 (as the code states it)
- Porter, S.C. (1989). Some geological implications of average Quaternary glacial conditions. *Quat. Res.* 32, 245–261.
  [Sa: about 500 m, roughly half the LGM]
- Reeh, N. (1991). Parameterization of melt rate and surface temperature on the Greenland ice sheet. *Polarforschung*
  59(3), 113–128. https://doi.org/10.2312/polarforschung.59.3.113 [Sa: the surface temperature from the annual air and
  the melt rate, refreezing included]
- RGI Consortium (2017). Randolph Glacier Inventory 6.0 (region 11: 3 927 glaciers, 2 092 km²; 11-01 Alps 3 892).
  https://glims.org/rgi_user_guide/regions/rgi11.html [Sa]
- Scherrenberg, M.D.W., Berends, C.J., Stap, L.B., van de Wal, R.S.W. (2023). *Clim. Past* 19, 399–418.
  https://doi.org/10.5194/cp-19-399-2023 (Huybrechts & de Wolde 1999's refreezing, `0.012·(T₀ − T)`, as used there)
- Seddik, H., Greve, R., Sugiyama, S., Naruse, R. (2009). arXiv:0901.1177 (read: Li et al. 2001's b values; FR = D/W)
- Spagnolo, M., Rea, B.R., Barr, I.D. (2022). The (mis)conception of average Quaternary conditions. *Quat. Res.* 105,
  235–240. https://doi.org/10.1017/qua.2021.48 (read)
- Spiegel, D.S., Raymond, S.N., Dressing, C.D., Scharf, C.A., Mitchell, J.L. (2010). Generalized Milankovitch cycles and
  long-term climatic habitability. *ApJ* 721, 1308–1318. [Sa]
- Suter, S., Laternser, M., Haeberli, W., Frauenfelder, R., Hoelzle, M. (2001). Cold firn and ice of high-altitude
  glaciers in the Alps: measurements and distribution modelling. *J. Glaciol.* 47(156), 85–96. [Sa: abstract and ETH
  record]
- Suter, S., Hoelzle, M. (2002). Cold firn in the Mont Blanc and Monte Rosa areas, European Alps: spatial distribution and
  statistical models. *Ann. Glaciol.* 35. (read; its tables of coefficients were not in the text)
- Tierney, J.E., Zhu, J., King, J., Malevich, S.B., Hakim, G.J., Poulsen, C.J. (2020). Glacial cooling and climate
  sensitivity revisited. *Nature* 584, 569–573. [Sa]
- Ugelvig, S.V., Egholm, D.L., Iverson, N.R. (2014, 2016). EGU abstracts EGU2014-14767 and EGU2016-13374 (read: the
  quarrying rule's exponents u¹ S² N³ and fracture density); the paper *JGR Earth Surface* 121 (2016), 2042–2068. [Sa]

Carried from `glacial_fine_sources.md` §6:
- Augustinus 1992/1995; Brook et al. 2006; Harbor 1992; Harbor et al. 1988; Hergarten 2021; Li et al. 2001;
  Liebl et al. 2023; Porter 2001; Prasicek et al. 2015; Sugden 1978.
- Sklar & Dietrich 2001 (as the code states it).

**Not reached in full text:**
- Reeh 1991's coefficient;
- Iverson 2012's equations;
- Ugelvig et al. 2016's fitted constants;
- Bernard et al. 2021's widths by rock;
- Coles 2014's distributions;
- Egholm et al. 2009's balance methods (the balance-gradient question stays open).
