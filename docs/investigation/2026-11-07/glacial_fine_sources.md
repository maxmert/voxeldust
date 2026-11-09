# Glacial landforms at the fine levels: sources, measuring sticks, and a formulation (B207 item 2)

2026-11-07. A read-only research note for ruling B207 (*"Do it if it will not remove believability and will bring cliffs in"*).
The question: how cirques with headwalls, U-shaped troughs with steep sides, hanging valleys, arêtes and horns can come
from published laws at the 128 m and 16 m levels, wherever the body's climate puts glaciers now or put them during its
glacial epoch.

Marks: **[S]** means sourced (full citation in §8). **[A]** means my own arithmetic or inference from sourced numbers.
**[C]** means read from this repository's code. Earth numbers are measuring sticks only, never targets.

---

## 0. The answer in five lines

1. **The law family exists and fits the steady fine solve.** The *glacial stream-power law* (Deal & Prasicek 2021,
   Hergarten 2021, OpenLEM in Liebl et al. 2023) is `E = K_g · q_i^θg · S^l`. Here `q_i` is the ice flux that the mass balance above
   the ELA carries down the drainage tree. It has the same shape as the river law the fine solve already stands each point on.
   The game's own macro ice laws (Nye's plastic thickness, Egholm's `ė = kₑ·u`, Egholm's balance) plus a published glacier
   width law (Bahr 1997; Prasicek et al. 2020) reduce to exactly this form, with `θg = 0.7` and `l = 1` **[A]**. Below, that
   is called the "macro-consistent form".
2. **Glaciers bring the HEIGHT of walls, not their ANGLE.** In OpenLEM the trough walls are "almost vertical" only because
   no hillslope rule acts. iSOSIA holds them at "hardly steeper than 45°" **[S]**. In the game the wall's angle is whatever
   hold the point stands under. Under today's `tan 35°` or Chuckanut's envelope, a 300 m trough wall stands at 35–38.5°,
   which is no cliff **[A]**. Cliffs come only with the rock-mass strength (B207 item 1). Earth's glaciated-valley envelope
   (Amerson et al. 2007, Idaho: `c = 300 kPa, φ = 25°`) gives vertical faces up to 71 m, 78° at 100 m and 52° at 300 m **[A]**.
3. **What the glacial law does bring:** flat, wide trough floors (on trunks the glacial slope is 7–11× gentler than the river
   slope at the same catchment), a sharp break at the floor's edge, hanging tributaries (Hergarten's ice surface as their
   base level), cirque floors at the glacier heads with a headwall where the law's slope passes the hold, and arêtes and horns
   where swaths and cirques meet from opposite sides.
4. **The largest risk is the HISTORY, not the law.** The macro solve uses TODAY's ELA for the whole 2.6 Myr epoch **[C]**.
   So every glacial form would lie where ice lies today, and most of it under that ice: 3.74 % of the home planet's land
   (G-ICE census). The classic ice-free troughs (Yosemite, the Alps, Norway) need a glacial-cycle history with a lower ELA.
   No law gives that history for an arbitrary body. It would be a named Earth history, an owner question (§6.6, Q1).
5. **No new data crosses for the bedrock form.** The fine tiles are solved by the planet's shard (B85/B86), which holds
   everything the law reads. Drawing today's glaciers as ice bodies at fine scale would be new data (an SL6 ask, or the
   one-volume fill pass).

---

## 1. What the game has today (read from the code) [C]

### 1.1 The macro (8 km) ice: `crates/terrain/src/solve.rs`

| Constant | Value | Source named in the code |
|---|---|---|
| `ICE_YIELD_STRESS_PA` τ | 1.0 × 10⁵ Pa | Nye 1952; Paterson 1994 (valley glaciers) |
| `ICE_DENSITY_KGM3` ρ | 917 | — |
| `ICE_ACCUMULATION_M_YR_K` | 0.1 m/yr/K (above the ELA, by the ablation-season T) | Egholm et al. 2009 |
| `ICE_ABLATION_M_YR_K` | 0.15 m/yr/K (below the ELA) | Egholm et al. 2009 |
| `ICE_BASAL_MELT_M_YR_K` | 0.05 m/yr/K (bed over freezing) | Egholm et al. 2009 |
| `GLACIAL_EROSION_K` kₑ | 1 × 10⁻⁴ (ė = kₑ·u, l = 1) | Egholm et al. 2009 |
| `GEOTHERMAL_FLUX_W_M2` | 0.065 | Pollack et al. 1993 |
| `ICE_CONDUCTIVITY_W_M_K` | 2.1 | Paterson 1994 |
| `ICE_PRESSURE_MELT_K_PER_M` | 8.7 × 10⁻⁴ | Paterson 1994 |
| `GLACIAL_EPOCH_YR` | 2.6 Myr | Earth's Quaternary, a named history |

- `fn ice_flow` (solve.rs ~2751). The balance times each node's area is carried down the river receiver tree, and the
  glacier ends where the sum runs out. The thickness is the lesser of `τ/(ρgS)` and `√(2τd/ρg)`, with `d` the distance to
  the margin. The speed is `u = q/(width·H)`, and **the width is the square root of the node's area (about 8 km)**, not a
  glacier width. Erosion `kₑ·u` happens only where `T_bed = T_year + G·H/k_ice ≥ −8.7×10⁻⁴·H`.
- **The epoch reads the present climate.** In the solve loop (`solve.rs` ~3383) the ice cut uses `c.ela_z`, the ELA of the
  climate over the relief as it then stands. No glacial-cycle cooling is applied. The cut runs over the last 2.6 Myr.
- **What crosses to the fine levels:** only the facies `FACIES_ICE` bit of each row, read on the FINAL field (`ice_mask`).
  It means "under ice today". The artifact (`artifact.rs`, 10 bytes a row) holds no ELA, no ice flux, no thickness and no
  record of past glaciation. It does hold everything needed to recompute them on the server: the rows' heights, receivers,
  rain class, temperature class, sea facies and province.
- **The ELA law** (`climate.rs::ela_z`): the height where the ablation-season temperature
  `T_mean + T₂·P₂(sin φ) + A·|sin φ| − Γ·h` falls to Ohmura's threshold for the node's rain,
  `P = 645 + 296T + 9T²` (Ohmura et al. 1992). Γ is `0.666·g/c_p`.

**A reading to check (not part of this question).** At Γ = 6.5 K/km, Egholm's numbers as transcribed give a balance
gradient of **0.065 m/yr per 100 m above the ELA and 0.098 m/yr per 100 m below** **[A]**. Norway's measured net-balance
gradients are 0.64–0.87 m w.e. per 100 m (maritime) and 0.20–0.61 (continental) (Rasmussen & Andreassen 2005) **[S]**. If
the transcription is right, the game's glaciers carry 3–13× less ice and reach farther below their ELA than Earth's. That
changes their width and length at the fine level. It should be checked against Egholm et al. 2009's methods (not reached
in this research).

### 1.2 The fine solve: `crates/terrain/src/fine/refine.rs`, `l1.rs`, `l2.rs`

- `l1::fine_rounds` and `refine::steady` work the same way. On each pass the single-flow receiver tree is built from the
  heights and the water `q = rain × area` is accumulated. Each point then stands over its receiver at
  `river_slope(U/k, q) = (U/(K_lp·k·q))^(1/2.2)`, held at `tan 35°` or at a hard bed's own hold (B206 `BedLaw::hold`: Perne
  under Culmann with Chuckanut's envelope).
- **U is fitted, not physical.** `half_step` moves each node's rise U until the fine mean equals the macro row
  (`(row/mean)^(n/2)`). **So any law added at the fine level changes the SHAPE inside a node, never its mean.** The amount
  of glacial erosion stays the macro's. This takes most of the risk out of the glacial law's absolute constants.
- The 16 m level adds only the law's detail finer than 128 m to today's drawn 128 m ground (B96, B179 Q4).
- The planet's shard solves the tiles and ships the finished heights; the client only reads them (B85, B86).

---

## 2. The published laws, by family

### 2.1 The erosion rule under ice: `E = K·u_s^l`

| Source | l | K | Calibration body | Note |
|---|---|---|---|---|
| Hallet 1979 [S] | 1 | — | abrasion theory | the classic linear rule |
| Egholm et al. 2009 [S, via code] | 1 | 1 × 10⁻⁴ | Alpine and Andean ranges | the game's macro |
| Harbor 1992; Seddik et al. 2009 [S] | 2 | 1 × 10⁻⁴ a m⁻¹ | — | `E = C·u_b²`. A V turns into a recognisable U "within 50 ka" at u_b 6–7 m/yr |
| Herman et al. 2015 [S] | ≈ 2 | — | Franz Josef Glacier, NZ | as cited by Cook et al. 2020 |
| Cook et al. 2020 [S] | 0.65 (R² 0.54) | 1 × 10⁻⁴ (E in m/a) | 38 glaciers | erosion scatters ×100 at a given speed. They recommend `l ≤ 1 (~0.65)` for landscape-scale models and `l ≥ 2` for single long profiles |
| Amundson & Iverson 2006 [S] | ⅓ in balance velocity | — | 46 hanging valleys, Jasper | valley morphology explains 55–85 % of hang heights |

The exponent is not settled. The game's `l = 1` (Egholm) sits inside the published range. Keeping it at the fine level
keeps one law at both levels.

### 2.2 The glacial stream-power law (the family that fits the steady solve)

**Hergarten 2021 [S]** (zero ice thickness, sliding only):

- sliding `v_s ∼ h^(ψ−1)·S^ψ`, flux `q_i = w·h·v_s`, so `E ∼ ((q_i/w)^((ψ−1)/ψ)·S)^l`
- width `w ∼ L^ξ` with ξ = 0.6 (Bahr 1997) or 0.58 (Prasicek et al. 2020, 52 000 glacier polygons); `L ∼ A^η` with
  η = 0.52 (Prasicek et al. 2020). So `w ∼ A^α`, α = ηξ ≈ 0.30, and Hergarten assumes `w ∼ q_i^α`
- `E = K_g·A_i^θg·S^l` with `θg = (1 − α)(ψ − 1)/ψ ≈ 0.47` for Glen's ψ = 3, and `A_i = q_i/p₀` (ice flux as an equivalent area)
- ice flux down the tree: `A_i = s·p_i/p₀ + Σ_donors A_i`, with `p_i = p·min[(H − H_e)/(H_f − H_e), 1]`. It is negative below
  the ELA `H_e`
- fluvial and glacial erosion together: `E = K_g·A_i^m·S^n + K_f·(A − A_i)^m·S^n` (the meltwater's own fluvial term)
- **the swath:** the U shape is not derived but put in. Every point within `w/2` of the cardinal flow line takes the line's
  ice flux ("extended ice flux"), and erosion still reads each point's own slope. "Since the extended ice flux is typically
  much larger than the original flux, the valley floor becomes fairly flat through time", and the V flanks are "pushed
  outwards by a new, fairly flat valley floor". A blend `A_eff = A^ε·A_i^(1−ε)` with ε = 0.25 keeps a slight cross-valley
  slope so tributaries still drain to the line. That blend is a numerical device, not a law
- **finite thickness (§6):** add the thickness h to the bed before the erosion step and subtract it after. Then "it sets a
  higher base level for tributaries at the boundary of the swath, which facilitates the formation of steep walls and hanging
  valleys"
- stated limits: designed for valley glaciers only; "will even fail completely, e.g., for piedmont glaciers … a plateau
  glacier would dissect the plateau into a network of U-shaped valleys"; cannot predict when U shapes form or how flat the
  floor is; the parameters are "lumped and phenomenological"

**Deal & Prasicek 2021 (the SIIM)** [S, abstract plus the descriptions in Hergarten 2021 and Liebl et al. 2023; the paper's
full text was not reached]: the same shape, but with an approximation for sliding plus deformation over alpine thicknesses.
It gives a lower concavity, θg = ⅓ for α = 0.25 and 0.31 for α = 0.3. It also gives an analytic steady state for coupled
glacial–fluvial networks, a power law between ice-surface slope and catchment area above the ELA, and a scaling of relief
with uplift.

**Liebl et al. 2023 (OpenLEM against iSOSIA)** [S]:

| Item | Value |
|---|---|
| Law | `E = K_g·A_i^m·S^n`, m/n = 0.5, n = l |
| K_g | 19 Ma⁻¹ (l = 1), 24 m⁻¹ Ma⁻¹ (l = 2). Fitted so 100 kyr of erosion equals iSOSIA's, so it is a model-to-model calibration |
| Width | `w = a·A_i^0.3`; "an ice flux of 10⁴ m³ a⁻¹ generates a glacier width of 150 m". **Set "more visually"** |
| Thickness/width | δ = 0.25 (Hergarten's default) |
| Result | OpenLEM and iSOSIA give "similar ice flow patterns and erosion rates". Overdeepenings, hanging valleys and confluence steps "roughly at the same locations". Trough incision about 350 m; the deepest floor point within about 30 m; the erosion discrepancy "less than 10 %" |
| Cross-section | OpenLEM: "a wide, flat-bottomed trough with steep sides", "almost vertical flanks". iSOSIA: "rounded, parabolic", flanks "hardly steeper than 45°". iSOSIA cannot run steeper than slope 1 and so "loses the ability to form largely vertical valley flanks, landforms that are, however, characteristic of most iconic glacial landscapes on Earth" |
| Timing | In OpenLEM the widening happens "entirely during the first 25 ka, followed by solely vertical incision" |

### 2.3 Steady long profiles, overdeepenings, hanging valleys

- **MacGregor et al. 2000** [S]: erosion ∝ sliding, and sliding follows the ice discharge, so the cut is deepest near the
  ELA and below confluences. The result is overdeepenings and hanging valleys from the flux contrast between trunk and
  tributary.
- **Anderson, Molnar & Kessler 2006** [S]: erosion ∝ ice discharge per unit width. A steady glacier carves "a parabolic dip
  in the long profile, deepest near the equilibrium line altitude", the profile steepens in the headwaters and flattens
  lower down, and the erosion peak lies at 30–40 % of the distance down to the glacial limit. The step at the junction of
  headwater tributaries appears only with a tributary-like valley-width distribution.
- **Prasicek et al. 2018 (JGR)** [S, abstract]: steady long profiles from the SIA plus an erosion rule. Glacial relief is
  less sensitive to uplift than fluvial relief, because a higher range also raises its mass balance and so its ice flux and
  erosion. **Prasicek et al. 2020 (EPSL)** [S, abstract]: in a steady 1D model built from the stream-power law, the SIA with
  an erosion rule, and a flow-length–area law for both rivers and glaciers, efficient temperate glaciers make a buzzsaw.
- **MacGregor, Anderson & Waddington 2009** [S]: ice-flux erosion alone does not make cirques. Explicit headwall rules are
  needed. Headwalls grow taller and retreat as floors flatten.

### 2.4 The cross-section: its shape and the time to make it

| Measure | Value | Source |
|---|---|---|
| Flank power law `y = a·x^b` (b = 2: parabola) | Tian Shan: b 1.027–3.503, mostly 1.3–2.5 | Li, Liu & Cui 2001 via Seddik et al. 2009 [S] |
| "Glaciality index" (mean flank b) | fluvial Marlborough 1.28; glacial Fiordland 1.54; Westland 1.5 → 1.3 as uplift rises 2 → 6 mm/yr | Prasicek et al. 2015 [S] |
| Glaciated vs fluvial valleys (same rocks) | "up to 30 % deeper", about ⅓ deeper for the same area; width `W_g = 1480·A^0.14` m vs `W_f = 1060·A^0.14`; about 80 % more cross-section; Olympics `W_g = 1690·A^0.21` vs 1260 | Amerson, Montgomery & Meyer 2007 (Idaho; Olympics from Montgomery 2002) [S] |
| Yosemite's glacial deepening | 500 ft (150 m) at the valley's lower end to 1 500 ft (460 m) at its head; preglacial depth about 2 400 ft (730 m); verticality from vertical joints in granite | Matthes 1930, USGS PP 160 [S] |
| Time to a U | about 10⁵ yr (Harbor et al. 1988); within 50 ka at u_b 6–7 m/yr (Seddik et al. 2009); ≥ 400 kyr of glacial occupancy in the Two Thumb Range (Brook et al. 2006, Geology); widening within 25 ka in OpenLEM | [S] |
| Persistence after the ice | the U→V conversion takes "approximately one-seventh to one-quarter of the relief turnover time" (relief/erosion rate): 8–113 kyr in Westland at 10–2 mm/yr, 200–350 kyr in Fiordland at about 0.6 mm/yr; a full U→V change only where uplift passes about 6 mm/yr | Prasicek et al. 2015 [S] |

### 2.5 Why trough walls are steep

- **Rock-mass strength controls the trough's form** (Augustinus 1992, 1995; Brook, Kirkbride & Brock 2004) [S]. Joint
  spacing, orientation and continuity count; intact strength "showed little relationship". Weak, closely jointed rock makes
  broad U-valleys; strong igneous rock makes "steeper-sided, narrower" ones.
- **Glaciated walls stand above the fluvial envelope in the same rocks** (Amerson et al. 2007) [S]. A Culmann limit fitted
  to the upper edge of the data gives `c = 100 kPa, φ = 20°, γ = 26.5 kN/m³` for fluvial valleys and **`c = 300 kPa, φ = 25°`
  for glaciated ones**. Their reading: "steep valley walls in glaciated basins increase the potential for bedrock
  landsliding". So the steep walls are partly TRANSIENT: oversteepened rock not yet relaxed. Paraglacial relaxation by
  rockfall and landsliding after the ice leaves is reviewed in Ballantyne 2002 [S].
- Culmann's critical angle by wall height, `H_c(β) = 4c·sin β·cos φ/(γ[1 − cos(β − φ)])` **[A]**:

| Wall height | Fluvial Idaho (100 kPa, 20°) | **Glaciated Idaho (300 kPa, 25°)** | Chuckanut, the game's B206 (150 kPa, 21°) |
|---|---|---|---|
| vertical up to | 22 m | **71 m** | 35 m |
| 100 m | 46° | **78°** | 57° |
| 200 m | 37° | **60°** | 44° |
| 300 m | 33° | **52°** | 38.5° |
| 500 m | 30° | **44.5°** | 34° |
| 1 000 m | 26° | **38°** | 29.5° |

  So a lawful glacial trough wall is a 40–50° wall with cliff bands tens of metres tall, plus near-vertical faces up to
  about 70–100 m. That matches iSOSIA's 45° and Oskin & Burbank's headwalls (below). Yosemite's kilometre of verticality
  needs a stronger, joint-controlled rock mass. That belongs to B207 item 1.

### 2.6 Cirques

| Measure | Value | Source |
|---|---|---|
| Length, width (means of regional means) | 744 m, 749 m (mostly 100–1 500 m) | Barr & Spagnolo 2015, Table 4 [S] |
| Height range H | mean 309 m, typically 150–600 m | same |
| L/W; L/H; W/H | 1.03; 2.58 (1.5–4.0); 2.72 | same |
| Axial gradient; "average" gradient | 24°; 28° | same (3 studies) |
| Mapping definition | floor partly under 20°; headwall partly steeper than talus (31–36°); headwall > 27° | Evans & Cox (1974/1995) via Barr & Spagnolo [S] |
| **Headwall slope, measured** | **tan 0.8 ± 0.1 (≈ 39°), n = 66**, Kyrgyz Range | Oskin & Burbank 2005 [S] |
| Headwall retreat vs vertical incision | 2–3× (Kyrgyz); 0.9–4.4 km of retreat against 0.4–1.3 km of incision; "ice-flux-based rules incompletely explain this" | Oskin & Burbank 2005 [S] |
| Cirque erosion rates | 0.008–5.9 mm/a; headwall about 5.8 vs sidewall 0.8 vs vertical 0.4 mm/a (Marie Byrd Land) | Barr & Spagnolo 2015 Table 1 [S] |
| Time to form | near-cirque form after about 400 ka, well developed after 600 ka, perhaps fully developed after about 750 ka of occupancy | Brook, Kirkbride & Brock 2006 (ESPL), via Barr & Spagnolo [S] |
| Floor vs ELA | the floor tracks a "composite" Pleistocene ELA; North Cascades floors about 50 m below the cirque glaciers' ELA | Porter 1989 via Barr & Spagnolo [S] |
| Headwall relief | "does not vary with precipitation or cirque floor altitude"; neighbouring peaks rise and fall with cirque floors | Mitchell & Humphries 2015 [S, abstract] |
| Process | undermining by rock fracture and plucking in the bergschrund | Sanders et al. 2012 [S] |

### 2.7 Arêtes and horns

No separate published law for them was found. The sources treat them as what is LEFT when cirques and troughs widen into
the interfluves. "Back-to-back cirques can merge" (Barr & Spagnolo 2015) [S]. Retreat of cirques across a range can "bevel
across an elevated alpine plateau" (Oskin & Burbank 2005) [S]. In a steady solve this is geometry **[A]**: two swaths or
cirques on opposite sides of a divide, each wall at its hold, meet in a knife-edge ridge (an arête). Three or more meet in a
horn. They only look distinct when the floors are wide and flat and the walls are steeper than the 35° of an ordinary
fluvial ridge.

### 2.8 The scale above the fine level (the macro's job, for completeness)

The buzzsaw: mean elevations follow the snowline (Brozović et al. 1997), no peak stands more than about 1 500 m over its
snowline (Egholm et al. 2009), it is seen in the Cascades (Mitchell & Montgomery 2006), and the hypsometry peaks near the
ELA (Brocklehurst & Whipple 2004). Valley widening near the ELA makes the next glaciation more sensitive (Pedersen & Egholm
2013) [S]. Because the fine level keeps each node's mean, peak lowering stays the macro's.

### 2.9 Ice caps and selective linear erosion

Under ice sheets, erosion is selective. Troughs form where ice converges and is warm-based. Plateaus under cold-based ice
are preserved (Sugden 1978) [S]. The macro already has the cold-bed rule. The swath law fails for plateau and piedmont ice
(Hergarten 2021) [S].

### 2.10 The glacial climate's history (Earth's; no general law found)

- Mean ELA depression in "average Quaternary glacial conditions": about 500 m (Porter 1989) [S]. Spagnolo, Rea & Barr 2021
  [S] call the "average Quaternary" concept a misconception at the global scale and prefer "composite".
- LGM ELA depression in the tropics: about 900 m ± 135 m. That is ΔT 4.7 ± 0.8 °C with the sea-level adjustment, or
  5.4 ± 0.8 °C without it (Porter 2001) [S].
- No published law was found that gives an arbitrary body's glacial-cycle amplitude from its own facts. On Earth it comes
  from orbital forcing amplified by feedbacks. For this game it is an unrecoverable history (ruling T9). It is as much a
  named history as the existing `GLACIAL_EPOCH_YR`.

---

## 3. The game's own laws already make a glacial stream-power law [A]

With the macro's Nye thickness `H = τ/(ρgS)` (perfect plasticity, ψ → ∞), Egholm's `E = kₑ·u` (l = 1), the speed
`u = q_i/(w·H)`, and a published width law `w = c_w·q_i^α` (α ≈ 0.30, Bahr 1997 / Prasicek et al. 2020):

```
E_g = kₑ · ρ g / (τ c_w) · q_i^(1−α) · S          (θg = 0.7, l = 1)
steady:  S_g = U · τ · w / (kₑ · ρ g · q_i)        H = kₑ · q_i / (w · U)        u = U / kₑ
```

This is Hergarten's form in the plastic limit, since `(ψ − 1)/ψ → 1` [A from S]. Keeping it reuses the macro's laws at the
fine level, so it is one law. Deal & Prasicek's θg ≈ 0.31–0.33 is the stated alternative, because it accounts for
deformation in thick ice. The bench can switch between the two.

### 3.1 Worked numbers (Earth gravity, Γ = 6.5 K/km, the macro's balance, Liebl's width `w = 150 m·(q_i/10⁴ m³ a⁻¹)^0.3`)

| Glacier | Catchment, mean height over the ELA | b (m/yr) | q_i (m³/yr) | w | **S_g at U = 1 mm/yr** | H | River slope at the same area, P = 1 m/yr | Amerson's W_g (stick) |
|---|---|---|---|---|---|---|---|---|
| cirque | 1 km², +300 m | 0.195 | 1.95 × 10⁵ | 366 m | 0.209 (11.8°) | 53 m | held at 35° | 1 480 m |
| valley | 10 km², +400 m | 0.26 | 2.6 × 10⁶ | 795 m | 0.034 (1.9°) | 327 m | 0.245 (13.8°) | 2 040 m |
| trunk | 50 km², +400 m | 0.26 | 1.3 × 10⁷ | 1 289 m | 0.011 (0.6°) | 1 008 m* | 0.118 (6.7°) | 2 560 m |

\* At U = 0.3 mm/yr the steady trunk would be 3.4 km thick. The macro's sheet bound `√(2τd/ρg)` gives 470 m at 10 km from
the margin. So the steady thickness only holds where uplift is fast. Elsewhere the thickness must be the macro's
"lesser of" rule, used only as the tributaries' base level (§5.1 step 6), never to set the bed's slope [A].

Readings [A]:

- the trunk floor is 7–11× gentler than a river at the same catchment, so over 5 km it drops about 55–170 m where a river
  drops 600–1 200 m. That is the flat floor
- the cirque floor at 12° sits inside Barr & Spagnolo's floors (under 20°, axial mean 24°)
- the step at a cirque-to-valley junction is `H_trunk − H_trib` ≈ 330 − 53 ≈ 270 m. Yosemite's hanging valleys come from
  150–460 m of deepening, the same order
- Liebl's swath widths are 25–50 % of Amerson's valley widths. Amerson measured valley width, not glacier width, and that
  is the one calibration this note cannot close (§6.4)

### 3.2 The ELA on the two bodies

- **Earth-like charter:** the code's own G-ICE test gives an equatorial snowline of 4 014 m against Earth's 4 500–5 000 m,
  and 11.29 % of the land under ice ([C], `owner_decisions_2026-09-21_water.md`). Earth measuring sticks: the Alps about
  2 900 m, maritime Norway 1 000–1 500 m.
- **Home planet** (1.00 g, tilt 55.1°, 288 K at the sea, the census) [A from the code's laws]. With the tilt past 54.7°,
  `s₂ ≈ +0.005`, so the annual-mean contrast `T₂` is about +0.26 K: the year's mean is almost the same at every latitude, and
  the poles have the hottest summers. At the equator (no season) the ELA ≈ (14.85 − 0.13 − T_Ohmura(P))/Γ: **2 540 m at
  150 mm/yr, 2 380 m at 423 mm/yr (the land's mean), 2 090 m at 1 000 mm/yr, 1 640 m at 2 000 mm/yr**, over the sea. It
  rises poleward by `A·|sin φ|/Γ`, with the seasonal amplitude A depending on the year's length and the sea's heat store:
  about +0.3 to +1.4 km at 45°. Ice covers 3.74 % of the land (the generator-21 census; not re-read for today's generator).
  The belt stand of 2026-10-11 reaches 6 119 m with a land mean of 2 010 m, so the equatorial and mid-latitude belts carry
  most of the home planet's glaciers.

---

## 4. Measuring sticks for the bench (Earth, readings only)

| Reading on the fine ground | Earth stick |
|---|---|
| glaciality index (mean flank b) in glaciated tiles | 1.4–1.54 low uplift; 1.28 fluvial (Prasicek 2015); Tian Shan 1.3–2.5 (Li et al. 2001) |
| glaciated vs fluvial valley depth and width at equal area | about ⅓ deeper, 1 480 vs 1 060 m prefactor (Amerson 2007) |
| trough wall mean angle | about 45° (iSOSIA), with cliff bands to about 70–100 m by the glaciated Culmann envelope |
| cirque L, W, H, L/H, headwall slope | 744, 749, 309 m; 2.58; tan 0.8 ± 0.1 |
| cirque floor vs ELA | about 50 m below the ELA (Porter 1989) |
| hanging-valley steps | about 150–460 m (Yosemite) |
| peaks over the ELA | ≤ about 1 500 m (Egholm 2009), the macro's own reading |

---

## 5. Recommended formulation for the game

### 5.1 What the solve computes, per pass, in glaciated tiles only

These are additions to `l1::fine_rounds`, to `refine::steady`, and to the 16 m level. They use the tree each pass already
builds.

1. **The ELA at each point:** the macro's `climate::ela_z` law, read with the laws the planet's shard holds (`climate_laws`
   from the charter's words; the wet share from the rows' sea facies; the node's rain from the row). The ablation-season
   temperature at the point's own height is `T_s = −Γ·(z − ELA)`. No new data crosses.
2. **The balance:** `solve::ice_balance_m_yr` (Egholm's three numbers) at the point's own height, times its area. Only dry
   points contribute; water and sea points give 0, as in the macro.
3. **The ice flux** `q_i`, carried down the fine tree by the same `accumulate` the water uses, under the macro's rule: a
   point with no positive flux holds no ice and passes on nothing. Ice entering the domain at the rim comes from the macro's
   ice flux on the crossing link. The shard recomputes that once per body from the rows, with the same walk as `ice_flow`
   and server-side only.
4. **The warm bed** (the macro's rule): erosion only where `T_year + G·H/k ≥ −8.7×10⁻⁴·H`, with `H` from the macro's
   lesser-of thickness. Cold ice leaves the ground fluvial. That is Sugden's selective erosion, and it is the plateau
   guard.
5. **The swath:** `w = c_w·q_i^α` (α = 0.30). Every point within `w/2` of a warm-bed glacier point takes that point's ice
   flux, the largest where swaths overlap. It is computed as a bounded distance walk over the graph from the flow line, not
   a per-point search.
6. **The slope:** where `q_i > 0`, the erosion rates add (Hergarten), so the steady slope solves `E_g(S) + E_f(S) = U`. The
   lesser of `S_g = U·τ·w/(kₑ·ρg·q_i·k)` and `river_slope(U/k, q)` is a close first form. An exact Newton step on the sum is
   a bench option. Here `k` is the point's own bed erodibility (B202), applied to the glacial term as well. That is an
   assumption **[A]**; the sources say rock-mass strength matters, not by how much.
7. **Hanging tributaries:** a point outside a swath whose receiver lies inside one stands over the receiver's ICE SURFACE
   (`h_r + H_r`), not over its bed (Hergarten 2021 §6). This is the only place the thickness enters.
8. **The walls:** a point outside the swath that stands under the neighbouring ice surface, or whose receiver is in the
   swath, holds at the **rock mass's critical slope for its wall height** (Culmann on the last pass's heights, as B192/B206
   do). Its envelope comes from B207 item 1's law by rock kind. Until that law lands, Amerson's glaciated envelope is a
   MARKED Earth calibration, the same pattern as Chuckanut. Above the trimline the point keeps today's hold.
9. **Headwalls, arêtes and horns are not separate rules.** A glacier head's law slope passes the wall hold near the divide,
   so the point stands at the hold: that is the headwall. Two walls meeting at a divide make an arête; three make a horn.
   Whether this is enough is the bench's first question. If cirques come out too small or shallow (Oskin & Burbank: flux
   rules "incompletely explain" retreat), the next law to research is MacGregor et al. 2009's headwall rule or Sanders et
   al. 2012's bergschrund process.
10. **The 16 m level:** it reads the 128 m glacier flow lines (`q_i`, w, H) from the 128 m record and redraws the swath
    edges and the wall and headwall holds at 16 m. Glacier flow lines are not re-solved at 16 m, and the cost stays local.

**The history, as the code stands:** the epoch's ELA is today's, so `f_g ∈ {0, 1}`: the glacial law where ice stands today,
the fluvial law elsewhere. If the owner adopts a glacial-cycle history (Q1), the steady form becomes the time-weighted
`f_g·E_g(S) + (1 − f_g)·E_f(S) = U`. That is lawful where the response time is far longer than a cycle [A], and Prasicek
2015's persistence rule says where an ice-free interval of Δt erases the form.

### 5.2 What the fine solve reads, and whether it crosses

| Input | Where it comes from | Crosses? |
|---|---|---|
| ELA, Γ, the seasonal amplitude | the climate laws on the charter's words and the rows (planet's shard) | no |
| the macro ice flux at the rim | recomputed from the rows by the shard, once per body | no |
| T_year, rain | the rows | no (already in the artifact) |
| province, beds, gravity | as today (B202, B206) | no |
| the rock mass's envelope by kind | B207 item 1 | no (server law) |
| **today's glaciers drawn at fine scale** (ice surface, ice share per cell) | new per-tile data | **yes: an SL6 ask**, or part of the one-volume fill pass (B99 step 4, B105) |

### 5.3 Cost (estimate) [A]

- Only tiles whose domain holds a point over its ELA, or a rim link carrying ice, run the glacial steps. On the home planet
  that is about the land under ice (3.74 %) plus its margins.
- Per pass: one more accumulate (O(n)), the swath walk (O(points in swaths × neighbours to w/2): at 128 m a 1.3 km swath is
  about ±5 points), and one wall-height read. The 16 m level reuses the 128 m flow lines. Expect tens of percent on
  glaciated tiles and nothing elsewhere. This is a bench reading, not a promise.
- Everything is closed-form under the float fence: one exponent (`q^0.3`), one division, Culmann's table. It is
  deterministic.

### 5.4 What stays uncalibrated or named

| Item | Status |
|---|---|
| width prefactor `c_w` | **uncalibrated.** Liebl's 150 m at 10⁴ m³/yr was set visually against iSOSIA. To bench against Earth's glaciated valley widths (Amerson; an Earth DEM tile of the Alps or Yosemite from the B79 set) |
| α = 0.30 | sourced (Bahr 1997; Prasicek 2020), but "cannot be derived directly from available data" (Hergarten) |
| the erosion exponent l | the game's l = 1 (Egholm) is in range; published 0.65–2 |
| the glacial-wall envelope | Amerson's glaciated Idaho fit as a MARKED Earth calibration until B207 item 1 |
| the glacial K by bed | assumption (§5.1 step 6) |
| the epoch's ELA history | today's ELA (current code); any cycle is a named Earth history (Q1) |
| the balance gradients | 3–13× under Norway's measured gradients if transcribed right (§1.1), a macro reading |

### 5.5 Risks to believability

1. **Hidden under today's ice.** Under the current history every trough lies under present ice. If the drawn ground is the
   BED with an ice texture, the floors read hundreds of metres too low: an empty trough painted white. The fine ice
   surface must be drawn (Q2). What shows above the ice (headwalls, arêtes, horns, nunataks, trough walls over the
   trimline) is believable on its own.
2. **No cliffs without the rock-mass law.** With `tan 35°` or Chuckanut, the new walls are smooth planes at 35–38°: "almost
   the same as before" again. Ship only together with B207 item 1, or with the marked glaciated envelope.
3. **Troughs everywhere above the ELA.** Ice caps on the home planet's high plateaus (the belts' level plateaus of 4–5 km
   stand about 2 km over an equatorial ELA) would be cut into a net of U-valleys if their bed counts as warm (Hergarten's
   own stated failure). Guard with the warm-bed rule, and read the plateau tiles first on the bench.
4. **Square or serrated forms.** The swath is a yes/no per point. At 128 m its edge steps by one point spacing. The 16 m
   redraw smooths it, but the wall foot must be read from the side (B93). Hergarten's ε blend is a device, not a law.
   Leave it out unless the bench needs it, and register it if it does.
5. **Rivers and lakes.** The finite-thickness tributary rule creates hanging steps. Any overdeepening makes closed fine
   hollows (tarns, finger lakes) that the 8 km lake records do not know. Dry hollows in cirque floors would read wrong.
   Count them on the bench before the world moves.
6. **Fjords.** Points under the sea are pinned at their base (the outlet rule), so a trough reaching the coast stops at the
   sea instead of cutting a fjord. Registered as a limit.
7. **The fitted U.** Flat floors push the node's fitted U up and so the ridges up. Wall heights grow with the valley
   spacing. Read the tallest walls and the needles (B93's census) first.
8. **Steady state is an idealisation.** Cirques need 400–750 kyr and U-valleys ≥ 100–400 kyr of occupancy. Under today's
   2.6 Myr history at a constant ELA, steady glacial forms are lawful where ice stands [A]. Under a cycle history they are
   not everywhere.

### 5.6 Questions for the owner

- **Q1. The history.** (a) Keep today's ELA: glacial forms only at and under today's ice, about 3.7 % of the home
  planet's land, mostly the belts' summits. (b) A named Earth history: the epoch's ELA lowered by `ΔT/Γ_body`, with ΔT from
  Porter 2001 (4.7 ± 0.8 K at the LGM) or Porter 1989's mean (about 500 m on Earth). That is a macro change (generator), a
  re-solve of every first solve, and ice-free troughs below today's glaciers. Recommendation: (a) for the first bench pairs,
  (b) put to the owner with the pairs.
- **Q2. Today's glaciers on the fine ground.** Draw the ice surface (the one-volume fill, or a per-tile ice word: an SL6
  ask), or the bed only?
- **Q3. The wall's envelope** until B207 item 1 lands: Amerson's glaciated fit, marked?
- **Q4. The width prefactor:** bench it against Earth's DEM valley widths?

### 5.7 Bench plan (pairs on the eight stands, from the side)

1. Find the stands under macro ice (`surface_bench --find-ice`, already written). Add one stand on a high plateau over the
   ELA and one Earth DEM tile (Alps or Yosemite) as the stick.
2. Make three variants per stand: today's ground; the glacial law with today's hold; the glacial law with the glaciated
   envelope.
3. Readings: the glaciality index, floor width over valley width, the wall angle distribution and the tallest wall, cirque
   L/W/H and headwall slope, hanging steps, closed fine hollows, links over 63°, peaks, and the cost per tile.
4. The owner's look from the side at each stand. Nothing goes into the world before that look (B207: "built only where
   they bring cliffs and keep believability").

**Confidence.** High that the law family fits the steady solve and that the macro's laws reduce to it. High that walls get
their angle from the rock mass, not from the ice. High that today's history hides most glacial forms under ice. Medium on
cirques emerging without a headwall rule. Low on the width calibration and on how believable the first pictures will be.

---

## 6. Sources

- Amerson, B.E., Montgomery, D.R., Meyer, G. (2007). Relative size of fluvial and glaciated valleys in central Idaho.
  *Geomorphology* 93, 537–547. https://doi.org/10.1016/j.geomorph.2007.04.001
- Amundson, J.M., Iverson, N.R. (2006). Testing a glacial erosion rule using hang heights of hanging valleys, Jasper
  National Park, Alberta, Canada. *JGR Earth Surface* 111, F01020. https://doi.org/10.1029/2005JF000359
- Anderson, R.S., Molnar, P., Kessler, M.A. (2006). Features of glacial valley profiles simply explained. *JGR Earth
  Surface* 111, F01004. https://doi.org/10.1029/2005JF000344
- Augustinus, P.C. (1992). The influence of rock mass strength on glacial valley cross-profile morphometry: a case study
  from the Southern Alps, New Zealand. *ESPL* 17, 39–51. https://doi.org/10.1002/esp.3290170104
- Augustinus, P.C. (1995). Glacial valley cross-profile development: the influence of in situ rock stress and rock mass
  strength, with examples from the Southern Alps, New Zealand. *Geomorphology* 14, 87–97.
  https://doi.org/10.1016/0169-555X(95)00050-X
- Bahr, D.B. (1997). Width and length scaling of glaciers. *J. Glaciol.* 43, 557–562.
  https://doi.org/10.3189/S0022143000035164
- Ballantyne, C.K. (2002). Paraglacial geomorphology. *Quat. Sci. Rev.* 21, 1935–2017.
  https://doi.org/10.1016/S0277-3791(02)00005-7
- Barr, I.D., Spagnolo, M. (2015). Glacial cirques as palaeoenvironmental indicators: their potential and limitations.
  *Earth-Science Reviews* 151, 48–78. https://doi.org/10.1016/j.earscirev.2015.10.004
- Brocklehurst, S.H., Whipple, K.X. (2002). Glacial erosion and relief production in the Eastern Sierra Nevada, California.
  *Geomorphology* 42, 1–24. https://doi.org/10.1016/S0169-555X(01)00069-1
- Brocklehurst, S.H., Whipple, K.X. (2004). Hypsometry of glaciated landscapes. *ESPL* 29, 907–926.
  https://doi.org/10.1002/esp.1083
- Brook, M.S., Kirkbride, M.P., Brock, B.W. (2004). Rock strength and development of glacial valley morphology in the
  Scottish Highlands and northwest Iceland. *Geogr. Ann. A* 86, 225–234. https://doi.org/10.1111/j.0435-3676.2004.00227.x
- Brook, M.S., Kirkbride, M.P., Brock, B.W. (2006). Cirque development in a steadily uplifting range: rates of erosion and
  long-term morphometric change in alpine cirques in the Ben Ohau Range, New Zealand. *ESPL* 31, 1167–1175.
  https://doi.org/10.1002/esp.1327
- Brook, M.S., Kirkbride, M.P., Brock, B.W. (2006). Quantified time scale for glacial valley cross-profile evolution in
  alpine mountains. *Geology* 34, 637–640. https://doi.org/10.1130/G22700.1
- Brozović, N., Burbank, D.W., Meigs, A.J. (1997). Climatic limits on landscape development in the northwestern Himalaya.
  *Science* 276, 571–574. https://doi.org/10.1126/science.276.5312.571
- Cook, S.J., Swift, D.A., Kirkbride, M.P., Knight, P.G., Waller, R.I. (2020). The empirical basis for modelling glacial
  erosion rates. *Nature Communications* 11, 759. https://doi.org/10.1038/s41467-020-14583-8
- Deal, E., Prasicek, G. (2021). The sliding ice incision model: a new approach to understanding glacial landscape
  evolution. *GRL* 48, e2020GL089263. https://doi.org/10.1029/2020GL089263
- Egholm, D.L., Nielsen, S.B., Pedersen, V.K., Lesemann, J.-E. (2009). Glacial effects limiting mountain height.
  *Nature* 460, 884–887. https://doi.org/10.1038/nature08263
- Egholm, D.L., Knudsen, M.F., Clark, C.D., Lesemann, J.E. (2011). Modeling the flow of glaciers in steep terrains: the
  integrated second-order shallow ice approximation (iSOSIA). *JGR Earth Surface* 116 (F2).
  https://doi.org/10.1029/2010JF001900
- Egholm, D.L., Pedersen, V.K., Knudsen, M.F., Larsen, N.K. (2012). On the importance of higher order ice dynamics for
  glacial landscape evolution. *Geomorphology* 141–142, 67–80. https://doi.org/10.1016/j.geomorph.2011.12.020
- Hallet, B. (1979). A theoretical model of glacial abrasion. *J. Glaciol.* 23, 39–50.
  https://doi.org/10.3189/S0022143000029725
- Harbor, J.M., Hallet, B., Raymond, C.F. (1988). A numerical model of landform development by glacial erosion. *Nature*
  333, 347–349. https://doi.org/10.1038/333347a0
- Harbor, J.M. (1992). Numerical modeling of the development of U-shaped valleys by glacial erosion. *GSA Bulletin* 104,
  1364–1375. https://doi.org/10.1130/0016-7606(1992)104<1364:NMOTDO>2.3.CO;2
- Hergarten, S. (2021). Modeling glacial and fluvial landform evolution at large scales using a stream-power approach.
  *Earth Surf. Dynam.* 9, 937–952. https://doi.org/10.5194/esurf-9-937-2021
- Herman, F., Braun, J. (2008). Evolution of the glacial landscape of the Southern Alps of New Zealand: insights from a
  glacial erosion model. *JGR Earth Surface* 113 (F2). https://doi.org/10.1029/2007JF000807
- Herman, F., Beyssac, O., Brughelli, M., et al. (2015). Erosion by an Alpine glacier. *Science* 350, 193–195.
  https://doi.org/10.1126/science.aab2386
- Herman, F., De Doncker, F., Delaney, I., Prasicek, G., Koppes, M. (2021). The impact of glaciers on mountain erosion.
  *Nature Reviews Earth & Environment* 2, 422–435. https://doi.org/10.1038/s43017-021-00165-9
- Li, Y., Liu, G., Cui, Z. (2001). Glacial valley cross-profile morphology, Tian Shan Mountains, China. *Geomorphology* 38,
  153–166. https://doi.org/10.1016/S0169-555X(00)00078-7
- Liebl, M., Robl, J., Hergarten, S., Egholm, D.L., Stüwe, K. (2023). Modeling large-scale landform evolution with a stream
  power law for glacial erosion (OpenLEM v37): benchmarking experiments against a more process-based description of ice
  flow (iSOSIA v3.4.3). *Geosci. Model Dev.* 16, 1315–1343. https://doi.org/10.5194/gmd-16-1315-2023
- MacGregor, K.R., Anderson, R.S., Anderson, S.P., Waddington, E.D. (2000). Numerical simulations of glacial-valley
  longitudinal profile evolution. *Geology* 28, 1031–1034.
  https://doi.org/10.1130/0091-7613(2000)28<1031:NSOGLP>2.0.CO;2
- MacGregor, K.R., Anderson, R.S., Waddington, E.D. (2009). Numerical modeling of glacial erosion and headwall processes in
  alpine valleys. *Geomorphology* 103, 189–204. https://doi.org/10.1016/j.geomorph.2008.04.022
- Matthes, F.E. (1930). Geologic history of the Yosemite Valley. *USGS Professional Paper* 160.
  https://www.nps.gov/parkhistory/online_books/geology/publications/pp/160/sec3d.htm
- Mitchell, S.G., Montgomery, D.R. (2006). Influence of a glacial buzzsaw on the height and morphology of the Cascade Range
  in central Washington State, USA. *Quaternary Research* 65, 96–107. https://doi.org/10.1016/j.yqres.2005.08.018
- Mitchell, S.G., Humphries, E.E. (2015). Glacial cirques and the relationship between equilibrium line altitudes and
  mountain range height. *Geology* 43, 35–38. https://doi.org/10.1130/G36180.1
- Ohmura, A., Kasser, P., Funk, M. (1992). Climate at the equilibrium line of glaciers. *J. Glaciol.* 38, 397–411.
  https://doi.org/10.1017/S0022143000002276
- Oskin, M., Burbank, D.W. (2005). Alpine landscape evolution dominated by cirque retreat. *Geology* 33, 933–936.
  https://doi.org/10.1130/G21957.1
- Pedersen, V.K., Egholm, D.L. (2013). Glaciations in response to climate variations preconditioned by evolving topography.
  *Nature* 493, 206–210. https://doi.org/10.1038/nature11786
- Porter, S.C. (1989). Some geological implications of average Quaternary glacial conditions. *Quaternary Research* 32,
  245–261. https://doi.org/10.1016/0033-5894(89)90092-6
- Porter, S.C. (2001). Snowline depression in the tropics during the Last Glaciation. *Quat. Sci. Rev.* 20, 1067–1091.
  https://doi.org/10.1016/S0277-3791(00)00178-5
- Prasicek, G., Larsen, I.J., Montgomery, D.R. (2015). Tectonic control on the persistence of glacially sculpted
  topography. *Nature Communications* 6, 8028. https://doi.org/10.1038/ncomms9028
- Prasicek, G., Herman, F., Robl, J., Braun, J. (2018). Glacial steady state topography controlled by the coupled influence
  of tectonics and climate. *JGR Earth Surface* 123, 1344–1362. https://doi.org/10.1029/2017JF004559
- Prasicek, G., Hergarten, S., Deal, E., Herman, F., Robl, J. (2020). A glacial buzzsaw effect generated by efficient
  erosion of temperate glaciers in a steady state model. *EPSL* 543, 116350. https://doi.org/10.1016/j.epsl.2020.116350
- Rasmussen, L.A., Andreassen, L.M. (2005). Seasonal mass-balance gradients in Norway. *J. Glaciol.* 51, 601–606.
  https://doi.org/10.3189/172756505781828990
- Sanders, J.W., Cuffey, K.M., Moore, J.R., MacGregor, K.R., Kavanaugh, J.L. (2012). Periglacial weathering and headwall
  erosion in cirque glacier bergschrunds. *Geology* 40, 779–782. https://doi.org/10.1130/G33330.1
- Seddik, H., Greve, R., Sugiyama, S., Naruse, R. (2009). Numerical simulation of the evolution of glacial valley cross
  sections. arXiv:0901.1177. https://arxiv.org/abs/0901.1177
- Spagnolo, M., Rea, B.R., Barr, I.D. (2021). The (mis)conception of average Quaternary conditions. *Quaternary Research*
  105, 235–240. https://doi.org/10.1017/qua.2021.48
- Sugden, D.E. (1978). Glacial erosion by the Laurentide ice sheet. *J. Glaciol.* 20, 367–391.
  https://doi.org/10.3189/S0022143000013915

Not reached in full text, so cited only for what their abstracts or other papers state: Deal & Prasicek 2021, Prasicek et
al. 2018 and 2020, Mitchell & Humphries 2015, Herman et al. 2015 (its exponent via Cook et al. 2020), Brook et al. 2006
(Geology), Augustinus 1992/1995, Egholm et al. 2009's methods (the balance constants as the code transcribes them).
