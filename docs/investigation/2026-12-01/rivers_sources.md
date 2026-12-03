# Proper rivers — the sources (2026-12-01; ruling B337; the design `rivers_design.md`)

A research pass for the design. Tags: **[V]** read at source; **[S]** second-hand (an abstract, a citing paper); **[M]** a standard
result not re-read here — each [M] is checked at source before it becomes a law in code.

## 1. The current
- Hydraulic geometry `w = aQ^b, d = cQ^f, U = kQ^m`, `b + f + m = 1`, `a·c·k = 1` — Leopold & Maddock 1953 (USGS PP 252,
  doi:10.3133/pp252): at a station b 0.26, f 0.40, m 0.34; downstream b 0.5, f 0.4, m 0.1 [M]. With the game's `3.9√Q` and
  `0.4Q^0.4`, continuity gives `U = 0.64·Q^0.1` m/s — slope-blind and gravity-blind (the factors cancel).
- Ferguson 2007, the variable-power equation (WRR 43, W05427, doi:10.1029/2006WR005422): `U/u* = a₁a₂(R/D84)/√(a₁² +
  a₂²(R/D84)^{5/3})`, `u* = √(gRS)`, `a₁ 6.5`, `a₂ 2.5`; deep limit Manning–Strickler, shallow limit `a₂R/D84`; gravel and
  boulder beds [form M, coefficients S]. Best of those tested on 2 890 field measurements (Rickenmann & Recking 2011, WRR 47,
  W07538) [S]; unreliable for an individual reach (Ferguson 2021) [S]. Rickenmann & Recking's discharge-based form [M — verify].
  Strickler 1923, Limerinos 1970 (USGS WSP 1898-B) [S/M].
- Grant 1997 (WRR 33:349): Froude ~0.7–1.3 in steep mobile beds, ~1 at the thalweg [S].
- The surface over the mean: the log law's depth average `u_s − U = u*/κ` [M]; the power law `α = 1/(1 + n)` [S]; readings: USGS
  0.85 (Rantz et al. 1982) [S], natural rivers 0.80 (Hauet et al. 2018) [S].
- Across the width: no closed profile [gap]; the lateral distribution method; Shiono & Knight 1991 (JFM 222:617) [M]; Dingman 2007
  (J. Hydrol. 334:17) the power-law section [S].
- Bends: Rozovskii 1957/1961 super-elevation `U²/(g·r_c)`; Dietrich & Smith 1983; Johannesson & Parker 1989 [M].

## 2. The channel's kind
- Montgomery & Buffington 1997 (GSA Bull. 109:596) [V]: dune-ripple, pool-riffle (S < 0.015), plane-bed (0.015–0.03), step-pool
  (0.03–0.065), cascade (> 0.065), bedrock; pool spacing 5–7 widths (pool-riffle), 1–4 (step-pool), < 1 (cascade).
- Steps: Abrahams, Li & Atkinson 1995 (WRR 31:2593) `1 ≤ (H/L)/S ≤ 2` [S]; Chin 1999 (Geomorphology 27:191) [S]; Grant, Swanson &
  Wolman 1990 (GSA Bull. 102:340) [S].
- Waterfalls: Scheingross, Lamb & Fuller 2019 (Nature 567:229) [S]; Groh & Scheingross 2021 (Geology 50:248) S > 3 % [S]; free
  overfall brink `0.715·y_c` (Rouse 1936) [M].

## 3. Whitewater and foam
- Hydraulic jumps by Fr₁ (Peterka 1958; Chow 1959) [S]; Bélanger's conjugate depth; undular trains to Fr₁ 1.5–2.9 (Chanson &
  Montes 1995) [S]; critical flow over an obstacle `Δz ≥ E − 1.5·y_c` [M].
- Standing waves `k·U₀² = g·tanh(kh)`; sheared profile (Teixeira 2019 in Muraro et al. 2021) [V]; Dolcetti et al. 2016 [S].
- Broken surface (Brocchini & Peregrine 2001) as bulk Fr > 2.92, We > 178 — indicative [V via Muraro].
- Bubble onset: dissipation `g·S·U ≈ 0.02 m²/s³` (Ulseth et al. 2019, Nat. Geosci. 12:259) [S]; plunging jets aerate past ~0.9 m/s
  (McKeogh & Ervine 1981; Wang, Bertola & Chanson 2016) [S].
- Emergent grains `h < D`; Lawrence 1997 regimes by h/D [M].
- White share: no law; reach regressions only (Dufficy, Eaton & Moore 2024, Hydrol. Process. 38:e70003) [V]; aerated water's
  albedo 0.15–0.40 (McMahon & Moore 2017) [S].
- Foam: the ocean's whitecap decay 1.4–4.8 s (Callaghan, Deane & Stokes 2012, JGR 117:C09015) [S]; river foam "seconds to days"
  (Schilling & Zessner 2011) [S]; no river half-life published.

## 4. The surface's roughness
- Horoshenkov et al. 2013 (JGR-ES 118:1864) [V]: flume, σ 0.11–0.97 mm, spatial correlation by U/u*; Nichols et al. 2016 [V via
  Muraro]; Noss et al. 2019 [V via Muraro]; Muraro et al. 2021 review: no general σ–Fr relation [V]. (σ ≈ 2.9·u*²/g is the study's
  own fit of 16 flume points, NOT a law.)
- Wind waves on a short fetch: JONSWAP [M]; Cox & Munk 1954 [S]; no river mean-square-slope law.

## 5. Shores
- Rating curves (Rantz et al. 1982) [M]; bankfull ≈ effective discharge (Andrews 1980, J. Hydrol. 46:311) [S]; mean flow ~12 % of
  bankfull at one station [S]; Leopold & Maddock's downstream relations at the mean annual discharge [M — verify].
- Capillary rise (Hazen; Terzaghi & Peck) [S]; Lane & Washburn in Lohman 1972 (USGS PP 708) [M].

## 6. Rendering
- Vlachos 2010 "Water Flow in Portal 2" (SIGGRAPH Advances) [V]: two phases, noise-offset phase, normal strength by speed.
- Van Hoesel 2010 tiled directional flow [S]; Neyret 2003 advected textures [S]; Yu, Neyret, Bruneton & Holzschuch 2009 (CGF
  28(2):239) scalable river animation [S]; Yu et al. 2011 (TVCG) Lagrangian texture advection [S].
- Unreal's Water plugin: a river spline with width, depth, velocity per point → a flow map; one water mesh [V]. Unity HDRP's river
  surface and current map; Crest's foam simulation (MIT) [S]. NatureManufacture R.A.M: spline mesh, flow along UV, vertex colours
  [S].

## No law found
The surface velocity's lateral profile (closed form); the white share; river foam's half-life; real rivers' surface roughness; a
waterfall's place from slope and discharge; the step spacing's constant; the wet band past capillary rise; a short fetch's slope
variance; a far river's LOD rule (the project's own: the share under the pixel).

## Pass 2 — read at source for R0 (B338; scratch `r0_notes.md`, `r0_*.txt`)

- **LEOPOLD & MADDOCK 1953 (PP 252) [V]:** the downstream relations are at the MEAN ANNUAL DISCHARGE ("equalled or exceeded … 1 day in
  every 4"), exponents b 0.5, f 0.4, m 0.1 (at a station 0.26 / 0.40 / 0.34, 20 Great Plains and Southwest sections), fitted by eye in
  cfs and ft; **NO UNIVERSAL COEFFICIENTS** ("the intercept values, a, c, and k, will vary"). The game's `w = 3.9√Q`, `d = 0.4·Q^0.4`
  (`vd_terrain::river`) do not come from PP 252 — an unsourced coefficient, a defect registered.
- **PARKER, WILCOCK, PAOLA, DIETRICH & PITLICK 2007** (JGR 112 F04005) — bankfull, single-thread gravel beds, D50 the surface median:
  `Q̂ = Q_bf/(√(g·D50)·D50²)`; `Ĥ = 0.382·Q̂^0.400` (so H = 0.382·g^−1/5·Q^2/5, grain-free), `B̂ = 4.63·Q̂^0.4667`,
  `S = 0.101·Q̂^−0.344` [S: three reproductions agree]; Parker's Manual 110 chapter (2003 data) gives gravel 0.368/0.405, 4.87/0.461,
  0.0976/−0.341, τ*_bf 0.049; sand 3.01/0.321, 0.274/0.565, 6.42/−0.397, τ*_bf 1.86 [V]. Width ∝ g^−0.233 at a fixed grain.
- **WILKERSON & PARKER 2011** (JHE 137:739, sand beds D50 0.062–0.5 mm): dimensional exponents B ∝ Q^0.669·D^0.0685, H ∝ Q^0.276·D^−0.155,
  S ∝ Q^−0.394·D^0.691 [S]; coefficients NOT read.
- **LI, CZAPIGA, EKE, VIPARELLI & PARKER 2015** (J. Hydraul. Res. 53:36) [V] — 230 reaches, Q_bf 0.34–216 340 m³/s, D 0.04–168 mm, sand to
  gravel in one closure, gravity explicit: `τ*_bf = 1220·D*^−1·S^0.53` (`D* = (Rg/ν²)^{1/3}·D`, R 1.65, ν 10⁻⁶ m²/s);
  `H_bf·g^{1/3}/(Rν)^{2/3} = 1220·S^−0.47`; `u*_bf/(Rgν)^{1/3} = 35.0·S^0.26`; sand's `Cz = 2.53·S^−0.19` with Engelund–Hansen.
- **ENGELUND & HANSEN 1967** [V]: `θ = hS/((s−1)d)`; dunes `θ′ = 0.06 + 0.4θ²`; upper regime `θ′ = θ`; skin `U/√(g h′ S) = 6 + 2.5 ln(h′/2.5d)`;
  Fort Collins flume, d 0.19–0.93 mm. **Wright & Parker 2004** [S]: skin `C_fs^−1/2 = 8.32(H_s/3D90)^{1/6}`, form `τ*_s = 0.05 +
  0.7(τ*·Fr^0.7)^0.8`; the stratification not read.
- **RICKENMANN & RECKING 2011** [S, constants checked]: `U** = 1.443·q**^0.6·[1 + (q**/43.78)^0.8214]^−0.2435`, `U** = U/√(gSD84)`,
  `q** = q/√(gSD84³)` — the VPE's asymptotes with a₁ 6.5, a₂ 2.5 (1.443 = 2.5^0.4; 1.443·43.78^0.2 = 6.5^0.6); R or d in Ferguson's
  own text unresolved.
- **PERENNIAL FLOW — PRANCEVIC & KIRCHNER 2019** (GRL 46:2084) [V]: surface flow where the supply `Q_o·A/A_o` passes the subsurface
  capacity `T·S`; network length ∝ `Q_o^β`; T's spatial law fitted on 17 mountain catchments (φ from curvature) — NO published law for T.
- **FRESH-WATER FOAM — MONAHAN & ZIETLOW 1969** [S]: whitecap area decays with τ = 3.85 s in salt water, 2.54 s in fresh (laboratory);
  Wu 2000 [V]: fresh lakes' coverage 0.3·U10^3.75 ppm against the oceans' 2·U10^3.75.
- **RIVERS' WATER (Case 2):** non-algal absorption `a*_NAP(443) = 0.041 m²/g`, `S_NAP 0.0123 nm⁻¹` (COASTLOOC; Babin et al. 2003) [S];
  scattering `b*(555) ≈ 0.5 m²/g` in every Case 2 region (Babin et al. 2003 L&O 48:843) [V]; inorganic backscattering 0.012 m²/g
  (Neukermans et al. 2012) [S]; CDOM from DOC (Mann et al. 2016, six Arctic rivers) [V] — DOC has no law in the world yet.
- **STEP-POOLS:** Abrahams et al. 1994/1995 `S ≤ H/L ≤ 2S` [V]; Wilcox & Wohl 2006 H/L/S = 1.4 "typical" [V]; Bowers Hollow Creek
  1.24, H ≈ 2× the crest clast [V]; experiments H ≈ D100 [S].
- **SMALL CHANNELS:** Govers 1992 rills `U = 3.52·Q^0.294` [S] — no gravity term (Earth-only); Leopold & Miller 1956 ephemeral
  channels b 0.5, f 0.3, m 0.2 [V]; the bankfull laws' data stop at Q_bf 0.34 m³/s (Li 2015) and H 0.25 m (Parker 2007).

## Pass 3 — the bed's grain (B339's grain law; scratch `r1_*`)

- **THE GRAVEL–SAND STATE — LAMB & VENDITTI 2016** (GRL 43:3777) [V], gravity explicit: `τ* = u*²/(RgD)`, `Re_p = √(RgD)·D/ν`; the
  onset of suspension `u*/w_s = 21.2·Re_p^−1.2` (1 < Re_p < 27.3; 0.4 above; Niño 2003), the wash load at three times it; D90 at
  incipient motion `u*_f² = f·R·g·D90·τ*_c50·(D90/D50)^−γ` (f 1.5, γ 0.9, D90/D50 3); D10 at the wash-load threshold; `D50 =
  √(D10·D90)`; settling by Ferguson & Church 2004 (`w_s = RgD²/(C1ν + √(0.75·C2·RgD³))`, C1 18, C2 1.0) [M]; τ*_c50 by Brownlie
  [M]. On Earth D50 jumps ~5 → ~1 mm at a bankfull shear velocity u*_f ≈ 0.1 m/s (Fraser, Peace, Red Deer, Saskatchewan rivers;
  Trampush 2014's compilation); the gap 1–5 mm; ×2 coarser on Mars. Under-predicts gravel D50, over-predicts sand D50.
- **THE SUPPLY:** Verdian et al. 2021 [V] talus b-axis 1.42 × F50 (the latent size, bare rock); Neely & DiBiase 2020 / Neely et al.
  2024 [V abstracts] — bare-rock sources follow fracture spacing, soil-only catchments supply 1–2 mm; Attal et al. 2015 [V] soils
  D50 0.10–1.15 mm, scree 35–66 mm (calibration data); Sklar et al. 2017 a framework without a calibrated law [S]; the soil's
  supplied size by weathering — NO LAW.
- **DOWNSTREAM FINING:** Sternberg `D = D0·exp(−αx)`, volume β = 3α (Chatanantavet et al. 2007 [V]); Attal & Lavé 2009 [S] mass loss
  0.1 %/km (quartzite) to 50 %/km (weak sandstone), independent of transport stage to τ*/τ*c ≈ 3.
- **D84/D50:** 2.35 (Lamb & Venditti's D90/D50 = 3 on a lognormal bed) [V]; Attal 2015's surface samples median 2.28 [V] — a
  calibration constant, no law; Parker 1990's surface-based relation the only process law (heavy).

## Pass 4 — fine beds and cohesive banks (B341 step 1's bench; read at source by a research agent, 2026-12-02)

The full notes, each item marked read at source [V], secondary [S] or inferred [I], kept here whole (the scratch copy is temporary).

### 0. Bottom line

1. **A published unified closure exists and it removes the collapse.** The *threshold-limited channel* (Dunne & Jerolmack 2020,
   generalised in Phillips et al. 2022): the channel adjusts to the entrainment threshold of the **most resistant material lining
   it**, `τ_bf = 1.2·max(τc_bed, τc_bank)`. Gravel rivers are bed-limited (the Shields threshold of D50); sand- and finer-bedded rivers
   with cohesive banks are **bank-limited**. When the bank limits, depth is `H = 1.2·τc_bank/(ρ g S)` — **independent of the bed
   grain**, so the "finer bed → shallower channel → finer bed" loop cannot run: the shear is fixed by the bank, and the bed grain
   follows from that shear (Lamb & Venditti then gives the bed, not the other way round). The sand relations (Parker/Wilkerson &
   Parker) were fitted on D50 0.062–0.5 mm [S] and are the wrong closure below sand.
2. **But at the measured reaches the same law gives 25–100 m-deep trenches**, because `H ∝ 1/S` and Earth's bank thresholds are
   3–10 Pa: Q 90 m³/s, S 1e-5 → H 55 m, W 2 m at τc 4.5 Pa. Every published closure I checked (Li 2015, Dong 2019, D&J 2020) gives
   the same pattern: at S ≈ 1e-5 bankfull depth is tens of metres (the Amazon at Óbidos: S 8.75e-6, H 48 m, τ_bf 4.1 Pa).
3. **The Earth data say the (Q, S) pairs themselves are off-Earth.** In the 710-reach global compilation (D&J 2018 supplement:
   Li 2015 + Trampush 2014 + Singer + Gaurav), fine-bedded rivers with Q 10–100 m³/s have **min S 1.0–1.8e-4** (median 5–6e-4); Q
   100–300 min 7.6e-5; no fine-bed river with Q < ~1 600 m³/s has S < 5e-5 except one backwater-affected station set. Earth's
   lowland ~90 m³/s mud/silt rivers sit at S ≈ 1e-4 with τ_bf 2.7–7 Pa (Tiffin R.: Q 55, S 1e-4, D50 0.094 mm, W 41, H 2.8). The
   threshold-limited law reproduces those at S 1e-4 (Q 90, τc 2 Pa → H 2.5 m, W 68 m). **The measured cause is more likely the
   reach slope (10× flatter than Earth's rivers of that discharge) or a backwater/lake reach than the channel law.**
4. A second published depth law with gravity explicit — **bank height limited by gravitational failure** (Pelletier 2021):
   `h_c = N_s·C/(ρ_b g)`, C ≈ 900·(clay %) Pa → h ≈ 0.35·(clay %) m on Earth. It bounds depth without the slope.
5. No published **mud-specific** mean-flow resistance law was found. Observed U/u* in fine-bed rivers: median 9.9 (q10–q90 4.2–19.5).

### 1. The threshold-limited channel (the unified gravel–sand–mud form)

**Dunne, K.B.J. & Jerolmack, D.J. (2020) What sets river width? *Science Advances* 6, eabc1505. doi:10.1126/sciadv.abc1505**
[V main text + SI; data OSF j7xn6]. **Phillips, C.B., Masteller, C.C., Slater, L.J., Dunne, K.B.J., Francalanci, S., Lanzoni, S.,
Merritts, D.J., Lajeunesse, E. & Jerolmack, D.J. (2022) Threshold constraints on the size, shape and stability of alluvial rivers.
*Nat. Rev. Earth Environ.* 3, 406–419. doi:10.1038/s43017-022-00282-z** [V accepted manuscript, ORA Oxford; Box 2].

Equations (SI eqs 1–6; Phillips Box 2 eqs 1–7):
- normal flow: `τ_bf = ρ g H_bf S`
- continuity: `Q_bf = U_bf H_bf W_bf`
- resistance: `U_bf = C_f √(τ_bf/ρ)` — **here C_f is the dimensionless Chézy U/u\*** (Phillips: `C_f = √(8/f)`), *not* Parker's
  `C_f = τ/(ρU²)`.
- closure: `τ_bf = (1+ε)·τc`, ε = 0.2 (Parker 1978 Part 2's lateral momentum diffusion; Phillips: "the value for ε depends on
  specific model choices… all reasonable choices would produce a near-threshold channel") [V in Phillips; Parker 1978 itself not read].
- generalisation (D&J 2020; Phillips: "⟨τ⟩ = (1+ε)·τc_max"): τc is that of the **most resistant material lining the perimeter**.
- solved: `H_bf = 1.2 τc/(ρ g S)`; `W_bf = g Q_bf S / (C_f (1.2 τc/ρ)^{3/2})` (D&J print it as `Q S/(C_f g^{1/2})·(1.2τc/(ρg))^{−3/2}`,
  identical); hence `U_bf = C_f √(1.2 τc/ρ)` (independent of g and S) and `W/H = Q S² g² ρ^{5/2} / (C_f (1.2τc)^{5/2})`.
- planform (D&J eq 3, Parker 1976's bar criterion recast): `ϵ = Q_bf S^{5/2} g² ρ^{5/2} / (C_f² (1.2 τc)^{5/2})`; braided for ϵ > 1,
  single-thread for ϵ < 1 (= `(√S/C_f)·(W/H)`, my check [V+I]).

Constants used by D&J: C_f = 8.69 (gravel mean), **11.12 (fine-grained, D50 < 1 cm, mean)**, 9.74 (all); "C_f ∼ 10¹" to first order;
C_f "varies over an order of magnitude" but "not systematically with grain size or any other tested variable" (SI Fig. S1).
τc: gravel from the Shields curve (van Rijn 2016 fit); fine-grained **a single representative τc = 8 Pa** "representative of sand-clay
mixtures" (their lab: 6–9 Pa for 40–100 % kaolinite-sand), inferred field range 3–10 Pa from `U*_bf ≈ 1.1 U*_c` applied to 56
fine-grained hydrographs. **Uncertainty: W_pred/W_obs for fine rivers (my rerun of their eqs on their data, n = 289): median 0.97,
q10–q90 0.17–6.1; H_pred/H_obs median 1.03, q10–q90 0.21–3.3** [V+I, `mud_tools/an_slope.py`].

Data range (D&J 2020 text): 0.01 ≤ D50 ≤ 700 mm, 8.75e-6 ≤ S ≤ 0.35, 0.2 ≤ Q_bf ≤ 216 340 m³/s; fine-grained (D50 < 1 cm) n ≈ 305.

Gravity: explicit. H ∝ g⁻¹, W ∝ g, U independent of g at fixed τc. τc_bed = τ*c (ρs−ρ) g D ∝ g; τc_bank of mud is a material stress
(Pa) — g-independent to first order in the cohesive limit (§3, Lapôtre 2019).

Field confirmation (D&J 2020): **Mullica River, NJ** — sand bed D50 ≈ 0.4 mm, muddy banks, Q_bf ≈ 4.5 m³/s, S 0.0008, W ≈ 5 m,
H ≈ 1.2 m; Mudbuster in situ bank-toe τc = 4.5 Pa (28 tests, 18 sections) vs 0.3 Pa for the sand; all 18 sections near
τ_bf = 1.2 τc_bank, none above 1.5×; Phillips Fig 3: τ_bf/τc = 1.13 (bank), 17 (bed), stress on the hydraulic radius.

What the law yields at the measured reaches (C_f 11.12) [I, `mud_tools/tlc_table.py`]:

| Q m³/s | S | τc Pa | H m | W m | W/H |
|---|---|---|---|---|---|
| 90 | 1e-5 | 0.5 | 6.1 | 54 | 8.8 |
| 90 | 1e-5 | 2 | 24.5 | 6.8 | 0.28 |
| 90 | 1e-5 | 4.5 | 55 | 2.0 | 0.04 |
| 90 | 5e-5 | 2 | 4.9 | 34 | 6.9 |
| 90 | 1e-4 | 2 | 2.5 | 68 | 28 |
| 1000 | 1e-5 | 4.5 | 55 | 22 | 0.4 |
| 4000 | 5e-5 | 4.5 | 11 | 445 | 40 |

W/H ∝ Q S²/τc^{5/2}: the result swings by orders of magnitude with τc and S. W/H < ~3 is not a self-formed channel (Lapôtre 2019
use W/h = 3 as the lower bound for channel formation, §5).

### 2. The regime criterion (which closure applies)

- **Which material limits** (D&J 2018, 2020; Phillips 2022) [V]: compare `τc_bed = τ*c (ρs−ρ) g D50` (Shields) with `τc_bank`
  (cohesive). D&J 2018: "most rivers with D50 > 1 cm are limited by gravel mobility, while most rivers with D50 < 1 mm are limited
  by bank mobility (if cohesive sediment is present)"; 1–10 mm is the rare gap. Phillips Fig 3 draws the divide at 2.5 mm. The
  minimum τc is sand's (~0.1 Pa from the Shields curve, D&J 2018); coarser grains are heavier, finer ones cohesive.
  [I] On another body the divide moves: bank-limited when `τ*c (ρs−ρ) g D50 < τc_bank`, i.e. `D_divide = τc_bank/(τ*c (ρs−ρ) g)`
  ∝ 1/g (≈ 1 cm on Earth for τc_bank 8 Pa, τ*c 0.045).
- **Whether the bank is cohesive at all** (Lapôtre 2019 citing Mitchener & Torfs 1996; Ternat 2008) [V in Lapôtre]: "Mud contents as
  low as 3 % by weight cause sand/mud mixtures to become cohesive, with cohesion increasing nearly linearly with mud content up to
  ~20–30 % mud". Mitchener & Torfs 1996 abstract [S]: cohesionless→cohesive "in the region 3 % to 15 % mud by weight". Without mud
  (and without plants) the bank is the bed material → Parker's bed-limited channel (wide sand rivers, braided) — Lapôtre 2019, D&J 2018.
- **Sand-relation domain**: Wilkerson & Parker 2011 define sand-bed rivers as D50 0.062–0.50 mm [S: abstract via search; ASCE page
  blocked]; Li 2015 notes their compilation is "rivers for which D < 25 mm" from 26 sources [V in Li 2015]. Below 0.062 mm the sand
  relation is extrapolated.
- **Transport-mode divide inside fine beds** (Ma et al. 2020, PNAS, doi:10.1073/pnas.1911225116) [V abstract/intro]: a discontinuous transport regime
  transition at D50 81–154 µm (silt / very fine sand vs coarser sand; flux differs up to 100×), tied to the suspension number. It
  bears on transport and bedforms (form drag), not directly on width/depth.
- **Normal flow at all?** All of the above assume uniform flow. Within the **backwater length L_b ≈ H/S** of a sea or lake the
  depth-slope product fails (Lamb et al. 2012 JGR; Mississippi ≈ 500 km at low flow) [S, two secondary statements]. At S 1e-5 and
  H 3–5 m, L_b ≈ 300–500 km [I]: many of the measured lowland reaches may be backwater reaches, where the depth is set by the
  downstream water level and no bankfull closure above applies. D&J deliberately took Selenga delta channels "outside of the range
  of the backwater effect".

### 3. The bank's critical shear stress τc_bank

| source | value / law | data | gravity | mark |
|---|---|---|---|---|
| D&J 2020 lab (Dunne, Arratia & Jerolmack 2019, EarthArXiv) | 6–9 Pa for sand/kaolinite 40–100 % clay | lab mixtures | material Pa | [V via D&J] |
| D&J 2020 field | 4.5 Pa bank toe, Mullica R. (sand 0.3 Pa) | 28 in-situ tests | material Pa | [V] |
| D&J 2020 inferred | 3–10 Pa; 8 Pa used globally | U*_bf ≈ 1.1 U*_c on 56 rivers | — | [V] |
| D&J 2018 | ≈5 Pa typical (few tens % silt-clay and/or moderate vegetation); ≈25 Pa max for all-silt-clay banks, citing Julian & Torres | — | — | [V] |
| **Julian & Torres 2006** (Geomorphology 76:193) | `τc = 0.1 + 0.1779·SC + 0.0028·SC² − 2.34e-5·SC³` (Pa; SC = % silt+clay) → 2.1 Pa at 10 %, 4.6 at 20 %, 10.2 at 40 %, 22.5 at 100 % | Dunn 1959 jet tests (via Vanoni 1977) | none (Earth soils) | [S: two theses agree] |
| **Ternat et al. 2008 via Lapôtre et al. 2019** | `τ*crit = τc/((ρs−ρ) g d) = τ*0(Re_p)·[1 + Ω·Re_p⁻²]`, `Ω = A_h β (1−cos φ)/(48 K_n² k_w ρ ν² d)`, `K_n = ((n_max−n_c)/(n_max−n))^{1/3} − 1`; `Re_p = √(R g d³)/ν`; τ*0 by Soulsby & Whitehouse 1997: `0.3/(1+1.2 Re_p^{2/3}) + 0.055(1−exp(−0.02 Re_p^{2/3}))`; constants A_h ≈ 1e-20 J (Hamaker), β = 12, φ = 52.5°, n_max = 1, n_c ≈ 0.26, k_w = π/6 | van der Waals, first-principles; flume and dry-basin rivers | **cohesive limit τc ≈ τ*0·A_h β(1−cos φ)/(48 K_n² k_w d³) — g-free** (Mars slopes 2.6× steeper = g_E/g_M) | [V] |
| Pelletier 2021 (cohesion, not τc) | `C ≈ (900 ± 70)·p_c` Pa (p_c clay %), 0 → ~90 kPa pure clay | Dafalla 2013, moisture 7–40 % | material | [V] |
| Mitchener & Torfs 1996 | cohesive transition 3–15 % mud; resistance peaks at 30–50 % sand | lab mixtures | — | [S abstract] |
| Hanson & Simon 2001 (loess streambeds, jet test) | wide range; `k_d = 0.2·τc^−0.5` | in situ | — | [S; range not verified] |

Flags:
- **The Ternat magnitude hinges on porosity.** Lapôtre take n = 0.263 for natural banks against n_c = 0.26, so K_n ≈ 0.0014; n = 0.30
  would weaken the cohesion ~190× [I: my arithmetic]. My evaluation with their constants: d_bank 10 µm → τc ≈ 0.27 Pa; 5 µm → ≈ 2 Pa;
  2 µm → ≈ 36 Pa (τc ∝ d⁻³ in the cohesive limit) [I]. The porosity acts as the calibration; Ternat 2008's own calibration not read.
- **Vegetation**: Lapôtre need σ* = 29 (a fitted multiplier, `τ*crit,total = (1+σ*)·τ*crit`) for deep vegetated rivers whose banks
  are coarse silt–fine sand (Dong 2019 compilation). On Earth, roots are a large part of bank strength; a fitted σ* is a knob.
- τc_bank is a **material property in Pa** that can be named as a calibration (Mullica's 4.5 Pa is the one direct in-situ
  bank-toe measurement in these papers; D&J's 8 Pa a representative lab value). Phillips 2022: "so few measurements of cohesive
  bank-toe material that no general trends can be reported"; silt/clay correlations give "only order-of-magnitude estimates".
- [I] The cohesive τc is g-free to first order (Lapôtre), but consolidation (porosity) follows overburden ∝ g; no source treats that.

### 4. Depth bounded by bank stability (gravity explicit)

**Pelletier, J.D. (2021) Controls on the hydraulic geometry of alluvial channels: bank stability to gravitational failure, the
critical-flow hypothesis, and conservation of mass and energy. *Earth Surf. Dynam.* 9, 379–391. doi:10.5194/esurf-9-379-2021** [V].
- `h_c = N_s·C/(ρ_b g)` (Taylor 1937; Chen et al. 1969; Hunter & Schuster 1968) — the PDF text is garbled; this form is the
  dimensionally correct one [V+I]. N_s for a saturated bank, φ 35°: ≈ 7.3 (60°), ≈ 6 (≈65°, used), ≈ 4 (75°), 2.5 (vertical); bank
  angle is the largest uncertainty (factor ≈ 3). With C = 900 p_c, ρ_b 1 700, N_s 6 → **h_c ≈ 0.35·p_c m** (my recomputation gives
  0.32).
- Test: 387 USGS gauges, Mississippi basin, depth from rating-curve bends, gNATSGO clay 5–150 cm: r = 0.42, RMSE 1.7 m, 84 % within
  ×2; depths < 2 m excluded.
- Velocity by a fitted Froude–discharge power law (F ∝ Q^−0.116 for its data), width by continuity — the Froude law is empirical.
- [I] Combined with §1 this gives two physical depth limits: the fluid threshold `1.2 τc_bank/(ρ g S)` and the bank-failure height
  `N_s C/(ρ_b g)`. Where the first exceeds the second (low S), banks fail before the flow can reach the threshold. Example: Q 90,
  S 1e-5, 15 % clay → h_c ≈ 4.9 m, U = 11.12·√(g h S) ≈ 0.24 m/s, W ≈ 75 m, τ_bf ≈ 0.48 Pa (below any cohesive τc). Q 10 at the same
  place gives W/H ≈ 1.7 — no self-formed channel. **No paper states this combination; it would need its own bench.**

### 5. Other bank-aware closures (empirical, for checks)

- **Lapôtre, M.G.A., Ielpi, A., Lamb, M.P., Williams, R.M.E. & Knoll, A.H. (2019) Model for the formation of single-thread rivers
  in barren landscapes… *JGR Earth Surface* 124, 2757–2777. doi:10.1029/2019JF005156** [V]: equilibrium `τ_bank ≈ τc_bank`;
  `τ_bank = ε(W/h)·τ_bed` (Knight et al. 1984 / Flintham & Carling 1988 rectangular-channel partition; the formula was garbled in
  extraction, see their eq 3 / Text S1); single-thread for 3 ≤ W/h ≤ W*, W* ≈ 200 (S < 1e-3), 65 (1e-3–1e-2), 20 (1e-2–1e-1) after
  Parker 1976 (`W* = 1/√(C_f S)`, g-free). Unvegetated mud-bank rivers tested: Quinn (NV), Amargosa (CA), Bonneville washes, Toiyabe
  streams — h 0.5–1.3 m, S 1e-4–5e-4, d_bank ≈ 8–10 µm.
- **Dong, T.Y., Nittrouer, J.A., Czapiga, M.J., Ma, H., McElroy, B., Il'icheva, E., Pavlov, M., Chalov, S. & Parker, G. (2019) Roles
  of bank material in setting bankfull hydraulic geometry as informed by the Selenga River Delta, Russia. *Water Resour. Res.* 55,
  827–846. doi:10.1029/2017WR021985** [V]: major-axis regression, n = 204 (Selenga, UK gravel, Fly, Siret, Llano), S 2.0e-5–2.2e-2,
  D_bed 0.03–176 mm, **D_bank 0.005–6.2 mm**, H 0.62–16.1 m: `τ*_bf = 932.9·S^0.517·D*_bed^−0.907·D*_bank^−0.184`,
  `H̃ = H g^{1/3}/(Rν)^{2/3} = 932.9·S^−0.483·D*_bed^0.0935·D*_bank^−0.184`, `ũ* = u*/(Rgν)^{1/3} = 30.5·S^0.259·D*_bed^0.0468·
  D*_bank^−0.092` (D* = (Rg/ν²)^{1/3}·D); exponent CIs ±0.02–0.07; closed with `Cz = U/u* = 2.53·S^−0.19` (Parker 2004/Li 2015) and
  Engelund–Hansen. Gravity explicit through D* and H̃. At S 1e-5 it also gives H ≈ 22 m (D_bed 0.1 mm, D_bank 10 µm), independent of Q [I].
  Selenga delta alone (OLS): `B = 20.3 Q^0.335`, `H = 0.257 Q^0.384`, `S = 3.11e-5 Q^0.309` (SI units; delta distributaries — S rises
  with Q).
- **Schumm, S.A. (1960) The shape of alluvial channels in relation to sediment type. USGS Prof. Pap. 352-B** [V]: `F = W/D = 255·M^−1.08`,
  `M = (S_c·W + S_b·2D)/(W + 2D)` (S_c, S_b = % silt+clay < 0.074 mm in bed and banks; D a maximum depth); 69 stable sections, Great
  Plains, mean annual Q 20–5 150 cfs; "neither mean annual discharge nor the mean annual flood significantly affects this relation";
  aggrading channels wider than M predicts, degrading narrower. Earth-only (no g), gives shape not size.
- Not read: Parker 1978 Part 1 (sand-silt river; D&J: lateral-suspension theories "failed to capture observed hydraulic geometry
  trends"); Francalanci et al. 2020 JGR (bank τc + bank form drag; Phillips: bank macro-roughness dissipates 60–70 % of the stress,
  so cohesive-bank rivers are narrower and deeper than without it); Millar & Quick 1998; Eaton et al. 2004 (gravel beds, bank friction
  angle).

### 6. Mean flow in mud/silt-bed rivers

- No mud-specific resistance law found at source. D&J use a constant C_f = U/u* = 11.12 for all fine-grained rivers.
- Observed U/u* on the compilation [I, my computation]: fine-bed (D50 < 1 cm) median 9.9, q10–q90 4.2–19.5; silt-bed (D50 < 62.5 µm,
  n = 11) 4.3–58 (median ≈ 9.8).
- Li et al. 2015 / Parker 2004 sand fit `Cz = 2.53·S^−0.19` (Dong 2019 eq 16) [V in Dong] — data D ≥ 0.04 mm.
- Ma et al. 2017 (Sci. Adv. 3:e1603114) [V abstract + text]: the Yellow River (silt–very fine sand) "tends toward upper-stage plane
  bed, yielding minimal form drag" — i.e. fine beds lose dunes earlier, so form drag drops; Engelund–Hansen's dune relation
  (Fort Collins, d 0.19–0.93 mm) does not cover them. Ma et al. 2020 PNAS: the regime switch at D50 81–154 µm. [I] A skin-friction
  (grain or plane-bed) resistance is the lawful candidate for silt beds, unbenched.

### 7. Check data (measured bankfull, from the D&J 2018 supplement unless noted)

| river | Q m³/s | S | D50 mm | W m | H m | τ_bf Pa | U/u* |
|---|---|---|---|---|---|---|---|
| Mullica R., NJ (D&J 2020; muddy banks, τc 4.5 Pa) | 4.5 | 8e-4 | 0.4 | ≈5 | ≈1.2 | — | — |
| Bear Creek below Brigden, Ont. | 27.9 | 3.3e-4 | 0.062 | 25.7 | 2.38 | 7.7 | — |
| Tiffin R. at Stryker, OH | 54.7 | 1.0e-4 | 0.094 | 41.2 | 2.76 | 2.7 | 9.3 |
| Lesser Slave R., AB | 107 | 1.1e-4 | 0.20 | 59.4 | 2.62 | 2.8 | 13.0 |
| Swan R. nr Kinuso, AB | 149 | 2.0e-4 | 0.29 | 42.1 | 3.78 | 7.4 | 10.9 |
| Jhelum at Srinagar | 396 | 1.37e-4 | 0.041 | 102 | 5.18 | 7.0 | — |
| Mohor, Gujarat | 1 133 | 4.6e-4 | 0.043 | 152 | 3.96 | 17.9 | — |
| Bhagirathi, W. Bengal | 1 671 | 5.8e-5 | 0.18 | 218 | 5.94 | 3.4 | — |
| Tonle Sap at Kompong Chhnang (reversing, backwater) | 7 079 | 1.67e-5 | 0.010 | 1 402 | 6.1 | 1.0 | — |
| Mississippi, Vicksburg–Angola | 42 475 | 4.73e-5 | 0.5 | 1 381 | 20.1 | 9.3 | — |
| Amazon at Óbidos | 216 341 | 8.75e-6 | 0.2 | 2 286 | 48.1 | 4.1 | — |

Slope by discharge on the same data (fine-bed D50 < 1 cm, positive slopes) [I, `mud_tools/an_slope.py`]:

| Q bin m³/s | n | min S | S q10 | S median | τ_bf q10/50/90 Pa |
|---|---|---|---|---|---|
| 1–10 | 60 | 1.7e-4 | 3.0e-4 | 1.4e-3 | 2.7 / 8.8 / 34 |
| 10–30 | 34 | 1.8e-4 | 2.0e-4 | 5.0e-4 | 2.9 / 9.3 / 26 |
| 30–100 | 32 | 1.0e-4 | 2.4e-4 | 6.0e-4 | 2.6 / 13.9 / 28 |
| 100–300 | 26 | 7.6e-5 | 1.2e-4 | 2.7e-4 | 2.6 / 6.1 / 16 |
| 300–1 000 | 39 | 2.0e-5* | 8.5e-5 | 2.4e-4 | 3.7 / 7.1 / 25 |
| 1 000–4 000 | 55 | 5.0e-5 | 9.0e-5 | 2.9e-4 | 5.4 / 15.7 / 77 |
| > 4 000 | 31 | 8.7e-6 | 1.8e-5 | 6.8e-5 | 4.8 / 7.8 / 29 |

*Sacramento River stations (Singer 2010), whose slopes include negative values — backwater/tidal; not normal flow.
Bias: mostly USGS gauges on stable single-thread reaches; wetlands, floodouts and anastomosing systems are under-sampled.

### 8. What this means for the measured collapse [I]

- The collapse is the sand relation used outside its domain plus a grain feedback the bank-limited law does not have. Replacing
  the closure by `τ_bf = 1.2·max(τc_bed, τc_bank)` fixes the loop; it does not fix the low-slope trenches, because at S 1e-5 every
  closure I found wants H of tens of metres for Earth's τ_bf of a few Pa.
- Earth has no fine-bed alluvial rivers at Q < ~300 m³/s and S < ~7e-5 in this compilation. The measured reaches (S 1e-5–5e-5 with
  Q 10–4 000) are therefore either (a) slopes too low by about ten times (worth checking the reach slope against the valley slope and
  sinuosity in the solve), (b) backwater reaches within H/S of a sea or lake, or (c) places where water spreads instead of keeping a
  self-formed channel (wetlands/floodouts/anastomosing). For (c) I found no published geometry law, only classifications (Nanson &
  Croke 1992 "low-energy cohesive floodplains"; Makaske 2001) — not read.
- Whatever the closure, it needs **a bank mud fraction** (or clay %) per place: the world has no law for the supplied fine fraction
  yet (rivers_sources pass 3: "the soil's supplied size by weathering — NO LAW"). That is the missing input for τc_bank (Julian &
  Torres SC %, Pelletier clay %, Ternat d_bank).

### 9. Uncertain or not verified

- Wilkerson & Parker 2011's D50 0.062–0.50 mm (abstract via search; full text not read).
- Julian & Torres 2006 polynomial (two theses agree; the paper itself not read).
- Pelletier's h_c formula (garbled PDF text; dimensionally reconstructed); Lapôtre's ε(W/h) formula (garbled).
- Parker 1978 ε ≈ 0.2 (via D&J 2020 and Phillips 2022, not the original).
- Backwater length L_b ≈ H/S (two secondary statements of Lamb et al. 2012).
- Hanson & Simon 2001 τc range; Mitchener & Torfs 1996 beyond the abstract; Francalanci 2020 (blocked).

### Sources

- Dunne & Jerolmack 2020: https://par.nsf.gov/servlets/purl/10223862 ; SI and field data https://osf.io/j7xn6/
- Dunne & Jerolmack 2018 (data supplement, `Global Datasets.csv`): https://esurf.copernicus.org/articles/6/583/2018/
- Phillips et al. 2022 accepted MS: https://ora.ox.ac.uk/objects/uuid:a1e6227a-a9bb-4676-8b6b-07d7096a3cbd
- Lapôtre et al. 2019: https://lamb.caltech.edu/documents/19713/Lapotre_et_al_2019.pdf
- Dong et al. 2019: https://www.sedimentology.geo.ttu.edu/wp-content/uploads/2019/02/Dong_et_al_2019.pdf
- Pelletier 2021: https://esurf.copernicus.org/articles/9/379/2021/esurf-9-379-2021.pdf
- Schumm 1960: https://pubs.usgs.gov/pp/0352b/report.pdf
- Julian & Torres 2006 as quoted: https://mspace.lib.umanitoba.ca/bitstream/handle/1993/30968/ (Red River thesis, Eq. 2.7);
  https://eprints.lib.hokudai.ac.jp/dspace/bitstream/2115/67165/1/Supapap_Patsinghasanee.pdf
- Ma et al. 2017: https://www.sedimentology.geo.ttu.edu/wp-content/uploads/2017/05/Ma_2017.pdf ; Ma et al. 2020 PNAS:
  https://lamb.caltech.edu/documents/19716/Ma_et_al_2019.pdf
- Lamb et al. 2012 (backwater): https://lamb.caltech.edu/documents/19617/Lamb_et_al_JGR_2012.pdf (not read; secondary statements)
- Wilkerson & Parker 2011: https://ascelibrary.com/doi/10.1061/%28ASCE%29HY.1943-7900.0000352 (abstract only)

## Pass 5 — the backwater zone and the delta top's slope (B342; read at source by a research agent, 2026-12-02)

The full notes, each item marked read at source [V], secondary [S] or inferred [I], kept here whole (the scratch copy is temporary).


Research notes, 2026-12-02. Read-only. Marks: **[V]** read at source (full text, or the abstract where that is what is said);
**[S]** secondary (a citing paper, an abstract summary, a conference abstract); **[I]** my own inference or algebra.
Equations that sat in images (Parker's e-book slides) are rebuilt by algebra and marked [I]. Where the rebuilt algebra matches
the source's own words, that is noted.

---

### 0. The short answer

1. **No published law gives a backwater-zone channel's width and depth from the local bed slope.** The theory papers
   (Lamb et al. 2012; Chatanantavet et al. 2012; Chadwick et al. 2019, 2020; Ganti et al. 2016) all **hold the channel width
   constant** through the backwater zone (taken from data or prescribed). The water surface comes from gradually varied
   flow (GVF) over that channel. [V]
2. **The field data:** below a river's normal-flow reach, the bankfull **cross-sectional area stays about constant**. The
   **width stays the same or narrows** (Mississippi: the depth-averaged width is roughly constant from 80 to 400 km;
   Trinity: −44 % over its first 28 km of backwater). The **depth grows** (Trinity ×1.95) because the bed falls below the
   receiving water's level. Bars shrink, lateral migration almost stops, and the cross-sections become narrower and more
   symmetrical. **Widening happens only** in the tidal funnel of tide-dominated mouths, or past bifurcations and plume
   spreading. [V]/[S]
3. **What sets the geometry there.** Lamb et al. 2012 find that the lower Mississippi is **near bankfull at the discharge
   where the flow is uniform all the way to the mouth** (normal depth ≈ depth at the mouth). That discharge is the
   M1→M2 transition, Q ≈ 3×10⁴ m³/s, with a recurrence of about 2 years. In their words, "the river channel morphology may
   be adjusted to a discharge where the flow is uniform and sediment can bypass the lower river" [V]. So **at the formative
   flow, the friction slope in the backwater zone is about the slope of the graded reach upstream, not the local bed
   slope** [I]. The bed is not in equilibrium with that slope: it lies below the receiving water level over the last
   ≈ H/S of the river. Both Nittrouer et al. 2012 and Smith, Mason & Mohrig 2020 put the start of the backwater zone
   **where the channel bed drops below the receiving water's level** [V].
4. **The length:** L_b = H/S (Paola & Mohrig 1996) is a scale, not a precise length. Lamb et al. 2012 give the exact
   form, Bresse's (1860) solution: at low Froude number the backwater reaches **≈ h_s/S** (h_s = the depth at the mouth),
   and a flood's drawdown reaches **at most 0.5·h_n/S** [V]. Samuels 1989 gives L ≈ 0.7·D/S [S].
5. **The slope a river builds on its delta top** (its formative slope where the ground is flatter): the **transport
   slope**. Assume constant formative Shields number, normal flow, and constant friction, after Paola et al. 1992. Then
   `S = R·Q_t / (α·Cz·τ*_form·Q)` for sand (Engelund–Hansen), where Q_t is the bed-material load at bankfull. Gravity
   cancels in S. The slope doubles with Q_t and halves with Q, as Parker's e-book states in words [V words, I algebra].
   The variable-Shields form, with bank grain size, is Dong et al. 2019 eq. 19c [V]:
   `S ∝ Q^−0.75 Q_t^0.75 D_bed^0.68 D_bank^0.14`.

---

### 1. Channel geometry in the backwater zone

### 1.1 Lamb, Nittrouer, Mohrig & Shaw 2012 [V]
*Backwater and river plume controls on scour upstream of river mouths: Implications for fluvio-deltaic morphodynamics.*
J. Geophys. Res. 117, F01002, doi:10.1029/2011JF002079. (Corrected 12 Oct 2015.)

- **GVF equation (their eq. 1).** `dh/dx = (S_b − C_f·F²)/(1 − F²)`, with `F = (Q²B/(gA³))^{1/2}`, B the top width, A the
  area, and w = A/h the depth-averaged width. **Normal depth:** `h_n = (C_f·Q²·B/(g·S_b·w³))^{1/3}`. Gravity is explicit.
- **The mouth control.** The plume is a homopycnal jet with spreading angle θ; `dw/dx = 2·tanθ` for x < 0. Measured θ is
  5–13°. The results are insensitive to the angle above about 1°: the plume holds the mouth's water near sea level, and
  the Mississippi's stage at the mouth rises less than 1 m in floods against more than 10 m upstream.
- **Sediment.** Engelund–Hansen, `Q_s = w·(RgD₅₀³)^{1/2}·(0.05/C_f)·τ*^{5/2}`.
- **Mississippi channel data.** USACE cross-sections from 1974–75, every 250–400 m:
  - Averages over the lower 500 km: S_b = 4.5×10⁻⁵, **depth-averaged width w = 533 m**, **top width B = 945 m**,
    C_f = 2×10⁻³ (Wright & Parker 2004). The depth-averaged width at Head of Passes is 520 m.
  - **Width trend (Fig. 11, §4.2 ¶36):** "Although the channel top width decreases in the downstream direction between
    river kilometer 500 and 200, the top width increases in the downstream direction in the lower 200 km … the
    depth-averaged width is relatively constant within 80 < x < 400 km and increases in the downstream direction within
    0 < x < 80 km." Downstream narrowing "cannot explain scour near the river mouth".
  - **Bed shape:** over the lower ~200 km the bed goes from downstream-sloping to horizontal, and becomes adverse near
    x = 35 km. "Normal flow is not defined for flat or adversely sloping beds."
- **The flow regime switch.** M1 (backwater, hs > hn) at low flow decelerates the flow and deposits. M2 (drawdown,
  hn > hs) at high flow accelerates it and scours. **The transition (eq. 4): `F_nf² = S_b / C_f`**, for a rectangular
  channel with hs ≈ hnf (the no-flow depth at the mouth).
- **Bankfull is near uniform flow (§5.4).** "the channel is near bankfull at Q = 3×10⁴ m³/s", which is also the
  dominant discharge (Biedenharn & Thorne 1994) and has a recurrence of about 2 years. At that discharge the model
  predicts the M1→M2 transition, i.e. uniform flow to the mouth. "These results suggest that the river channel
  morphology may be adjusted to a discharge where the flow is uniform and sediment can bypass the lower river."
- **The characteristic-discharge idea** "is unclear if it holds in the backwater zone". The persistent backwater zone
  exists because of the variable discharges. Under a single discharge, the models "evolve to normal flow conditions
  everywhere" (citing Parker's online e-book).
- **Planform (§5.4 ¶46).** Sinuosity is lower in the lowest ~300 km. Migration exceeded 120 m/yr above x = 500 km
  (1877–1924) and fell below 10 m/yr in the lower 300 km (Hudson & Kesel 2000). Bars are degraded.

### 1.2 Nittrouer, Shaw, Lamb & Mohrig 2012 [V]
*Spatial and temporal trends for water-flow velocity and bed-material sediment transport in the lower Mississippi River.*
GSA Bulletin 124(3/4): 400–414, doi:10.1130/B30497.1.

- **Backwater length:** `L_b = H·S⁻¹` (Paola & Mohrig 1996), with H the characteristic flow depth and S the
  water-surface slope. The Mississippi has H = 10–30 m and S ≤ 10⁻⁵. Teshio River: L_b = 20 km (H = 6 m, S = 3×10⁻⁴).
- **Where backwater starts:** "backwater flow begins near RK 650 (coincidently where the channel-bed elevation begins to
  fall below sea level)".
- **GVF equation (eq. 7):** `dH/dx = (S − C_f·Fr²)/(1 − Fr²)`, with τ_b = ρ·C_f·U². C_f is fitted to the stage profiles:
  0.0045 at Q = 38,400 m³/s and 0.007 at 11,750 m³/s.
- **Cross-sectional area.** At low flow (10–15×10³ m³/s) it grows downstream, from ~10,000 m² above RK 400 to 16,500 m²
  at Head of Passes. At high flow (> 35×10³) it *shrinks* downstream, from 25,000 m² at RK 800 to 16,500 m² at Head of
  Passes. The high/low area ratio is 2–3× above RK 400 and goes to 1 below RK 200.
- **Depth:** above RK 650 the depth roughly doubles from low to high flow. Below RK 150 it rises only ~10 %.
- **Width (Fig. 8B):** "Width also varies as a function of water discharge, with the magnitude decreasing downstream
  through the backwater reach". At high flow, "the cross-sectional area decreases downstream, because the channel width
  decreases and the water-surface elevation does not increase commensurately".
- **Velocity:** at 7,500 m³/s, 1.07 m/s at RK 550 falls to 0.49 m/s at Head of Passes. At 40,000 m³/s, 2.14 m/s at
  RK 350 rises to 2.44 m/s at Head of Passes.
- **Bed:** Exner predicts aggradation from RK 600 to 150 and erosion below RK 150. In the last 165 km, up to 40 % of the
  bed is relict substrate.
- **Lateral migration:** ~38 m/yr above RK 700, ~62 m/yr at RK 450–700, under 1 m/yr below RK 300 (Hudson & Kesel 2000).
  Width is kept by bar accretion balancing bank erosion; without bar growth, migration stops.

### 1.3 Smith, Mason & Mohrig 2020 — the lower Trinity River, Texas (micro-tidal)
*Reach-scale changes in channel geometry and dynamics due to the coastal backwater effect: the lower Trinity River,
Texas.* Earth Surf. Process. Landforms 45(3): 565–573, doi:10.1002/esp.4754 (online 2019).

- **The abstract [V]:** the backwater zone begins "where the median channel bottom elevation drops below sea level". It
  has "smaller point bars, narrower and more symmetrical cross-sectional channel geometry, lower channel migration rates,
  and little to no bend deformation or cutoffs".
- **Mohrig, Smith & Mason, AGU FM 2015 EP53D-01 [S, abstract read through a summarising fetch]:** over the 50 river km
  below that point, the vegetated channel width drops 44 % and the depth rises 1.95×, so width/depth drops 66 %.
  All of the change happens in the first 28 km. Lateral migration slows ~75 %.
- **AGU FM 2015 EP31C-1024 poster [S]** (Trinity against the macro-tidal Chehalis):
  - Trinity: bankfull width falls, depth rises, **bankfull area nearly constant**, bankfull Q constant at ~900 m³/s.
  - Chehalis: width and depth both rise, and Q_bf grows from ~800 to 10,000 m³/s because of the tidal prism.
- **Fernandes, Smith & Mason (EarthArXiv preprint) [V, table]:** L_b ≈ 50 km and mean backwater width 70 m for the
  Trinity; L_b ≈ 700 km and mean backwater width 900 m for the lower Mississippi.

### 1.4 Other observations
- **Gugliotta & Saito 2019** [S, from the JpGU abstract summary]. *Matching trends in channel width, sinuosity, and depth
  along the fluvial to marine transition zone of tide-dominated river deltas.* Earth-Sci. Rev. 191: 93–113.
  - Five tide-dominated deltas show an **upstream, fluvially controlled tract** with roughly constant width, fairly high
    sinuosity and depth **increasing seaward**.
  - The **seaward tract** widens seaward (the tidal funnel), has low sinuosity, and grows shallower seaward.
- **Wahbi & Blum 2023.** *Downstream morphological and sedimentary transformations in modern continental-scale rivers.*
  The Sedimentary Record 21(1), doi:10.2110/001c.90009 [V].
  - Rivers: Mississippi, Irrawaddy, Niger, Paraná, Indus. **L_B ≈ 600 RK for the Mississippi and 300–400 RK for the
    others.**
  - **Gradients:** normal reaches are < 1×10⁻⁴, ~2.3× the upper backwater and ~3.4× the lower backwater. The lower
    backwater runs 2×10⁻⁵ (Irrawaddy, Paraná) to 5×10⁻⁵ (Niger).
  - Belt width over channel width falls from ~22 (sinuous normal reaches) to 4.40 in the upper backwater and 1.26 in the
    lower. The transformation happens over the upper ~60 % of L_B.
  - They place the transition partly by "the downstream narrowing of the low-flow channel".
- **Fernandes, Törnqvist, Straub & Mohrig 2016.** *Connecting the backwater hydraulics of coastal rivers to fluvio-deltaic
  sedimentology and stratigraphy.* Geology 44(12): 979–982, doi:10.1130/G37965.1 [V abstract]. Channel-belt width for the
  Mississippi and Rhine collapses onto one curve when distance is scaled by L_b and width by the mean channel width.
- **Dong et al. 2019, Selenga delta (Lake Baikal)** [V]. Distributary orders 1–5 are in normal flow; the downstream
  reaches are in backwater.
  - Bed grain fines from coarse gravel to mud over ~35 km.
  - Slope, Q_bf, B and H all fall with bifurcation order; S falls ~10×.
  - "sand-bed deltas with multiple distributary channels maintain smaller bankfull Shields numbers".
  - Dunne & Jerolmack 2020 chose their Selenga channels "outside of the range of the backwater effect" [V]: **the
    threshold-channel law was calibrated outside backwater.**
- **Prasojo, Hoey, Owen & Williams 2022** [S, not read]. *Down-delta hydraulic geometry and its application to the rock
  record.* Sedimentology 70(2): 362–380. 3,823 distributary widths from 66 deltas against the trunk's bankfull Q.
  A possible check for distributary widths.

### 1.5 What sets bankfull geometry there — synthesis [I unless marked]
- **(a) The bankfull area is carried down from the normal reach.** Q_bf is constant (Trinity [S]), and at bankfull the
  flow is near uniform (Lamb 2012 [V]). U and A therefore change little. The Mississippi's high-flow area falls 25,000 →
  16,500 m² [V] because it is a drawdown (M2) at Q above bankfull.
- **(b) The depth grows because the bed is cut below the receiving level.** Low flows deposit in the upper backwater zone
  and floods scour within ~0.5·h_n/S of the mouth [V Lamb, Chatanantavet]. The bed is not graded to the local water
  surface.
- **(c) The width is held or narrowed.** Bar growth, which balances bank retreat, almost stops (Nittrouer 2012 [V]). The
  banks become muddy, with sand/mud ratios falling from 0.65 to 0.07 (Wahbi & Blum [V]).
  - No published law gives the narrowing.
  - The data span 0 % (Mississippi depth-averaged width; Gugliotta's upstream tract) to −44 % (Trinity, one river).
  - **The lawful default is the published models' own: the width of the last normal-flow reach, held.** Trinity's
    narrowing could be a named calibration, but it rests on one micro-tidal river.

---

### 2. The backwater length and a criterion for "in backwater"

### 2.1 Forms of the length
| Form | Source | Mark |
|---|---|---|
| `L_b = H/S` (H the characteristic or bankfull depth, S the water-surface or bed slope) | Paola & Mohrig 1996, *Palaeohydraulics revisited*, Basin Res. 8(3): 243–254, doi:10.1046/j.1365-2117.1996.00253.x; derived from scaling the momentum equation (Paola 2000) | [S] via Nittrouer 2012, Ganti 2016, Chadwick 2019 [V] |
| **Bresse (1860)**, wide rectangular channel with Chézy friction: `L·S_b/h_n = V_L − V_s + (1 − F²)[Z(V_L) − Z(V_s)]`, with `V = h/h_n`, `V_s = h_s/h_n`, `Z(V) = (1/6)·ln[(V²+V+1)/(V−1)²] − (1/√3)·arctan[√3/(2V+1)]`; L is where the depth is within 5 % of h_n (V_L = 0.95 as printed) | Lamb et al. 2012 eqs. 5–6 | [V] as printed; check the signs against Chow 1959 before coding |
| **Low-F limits (F < 0.1):** backwater `L ≈ h_s/S_b` when h_s/h_n ≫ 1; **maximum drawdown `L·S_b/h_n = 0.5`**; L → 0 as h_s/h_n → 1; "hn/Sb … does not characterize well the backwater length, but it does approximate twice the drawdown length" | Lamb et al. 2012 §5.2 | [V] |
| `L = 0.7·D/S`, D the bankfull depth, read as the length a downstream disturbance affects | Samuels 1989, Proc. ICE Part 2, 87: 571–582 | [S] (practitioners' notes; original not read) |
| Linearised decay: `η ∝ exp(−x/λ)` with **`λ = h_n(1 − F²)/(3S)` (Chézy)** or **`0.3·h_n(1 − F²)/S` (Manning)**; a perturbation falls to 10 % at 0.77 or **0.69·h_n/S**, which matches Samuels' 0.7 | algebra on Lamb's eq. 1 | [I] |

**Gravity:** it is explicit in h_n, F and the GVF equation. L_b = H/S itself has no g; it enters through H.

### 2.2 Published criteria for a reach being in backwater
- **Depth deviation:** a reach is in backwater where the GVF depth differs from the normal depth by more than 5 %
  (Lamb 2012) [V].
- **Bed below the receiving level:** backwater starts where the bed (median, or the 40th-percentile elevation) drops
  below the receiving water level. Used by Nittrouer 2012 (Mississippi RK 650), Smith et al. 2020 (Trinity) and Wahbi &
  Blum 2023 ("the location where the mean depth of the channel descends below sea level") [V].
  - [I] This is the same thing as `x < L_b`. A bed graded at slope S_n, under a bankfull depth H_n that meets the level at
    the mouth, lies below the level for exactly `x < H_n/S_n`.
  - **It is the ground-only test the game can use** without first knowing the backwater channel.
- **Distance ratios** (avulsion and morphology markers, not hydraulic definitions):
  - Avulsion nodes: L_A ≈ 0.5–2·L_b (Chadwick et al. 2020 PNAS [V]); ~0.45–0.5·L_b in experiments (Ganti et al. 2016
    Sci. Adv. [V]); X_min ≈ 0.5–1.2·L_b in models (Chatanantavet et al. 2012 GRL 39 L01402 [V]).
  - The avulsion exclusion zone is x < 0.5·L_b, where flood scour acts (Chatanantavet 2012 [V]).
  - Morphological change takes place over the upper ~60 % of L_B (Wahbi & Blum [V]).
  - Huanghe: L_b = 21–54 km (H_bf 2–5 m, S = 8.8×10⁻⁵ to 1.0×10⁻⁴); the avulsions fall inside it (Ganti et al. 2014
    GRL [V]).

---

### 3. The slope a river builds on its delta top or alluvial plain

**The finding [V]:**
- On a delta the topset stands at the **normal-flow transport slope** set by the water and sediment supply. Chadwick
  2019: the initial bed is "a uniform downstream slope set to the transport slope for normal flow". Chadwick 2020: the
  river "adjusts to maintain a transport slope as the river mouth … prograde[s]" (Paola 2000).
- With one discharge and no progradation, a backwater zone aggrades until it is in normal flow and bypass (Lamb 2012
  citing Parker's e-book).
- A prograding delta at constant sea level forces the topset to aggrade (Muto & Swenson 2006, via Lamb 2012) [S].

### 3.1 Constant formative Shields number (Paola, Heller & Angevine 1992; Parker e-book ch. 24)
- **Source [V words]:** Parker's e-book (*1D Sediment Transport Morphodynamics …*, ch. 24 "Approximate formulation for
  slope and bankfull geometry of rivers"; ch. 3 and ch. 25 slides).
  - "Paola et al. (1992) were the first to propose the assumption of constant bankfull Shields number". Three relations:
    quasi-normal bankfull flow, a bed-material transport law, and a specified τ*_form.
  - "Slope: doubling the water discharge halves the slope; doubling the bed material load doubles the slope. Width:
    doubling the bed material load doubles the width; doubling the water discharge without changing the bed material
    load does not change width … Depth: doubling the water discharge doubles the depth; doubling the bed material load
    halves the depth."
  - **τ*_form ≈ 1.86 for sand-bed rivers** (ch. 25; "loosely about 1.9" in ch. 3). **0.0487 for gravel**, with Parker's
    1979 transport law (ch. 24).
- **The algebra [I]** (constant Cz = U/u* = C_f^{−1/2}; normal flow; `q_t* = φ(τ*_form)`):
  - `B = Q_t / (φ·√(RgD)·D)`
  - `H = τ*·R·D / S`
  - `U = Cz·√(gRDτ*)`
  - **`S = Cz·τ*^{3/2}·R·Q_t / (φ·Q)`**
- **Sand (Engelund–Hansen, φ = α·Cz²·τ*^{5/2}, α = 0.05):**
  - **`S = R·Q_t / (α·Cz·τ*_form·Q) = R·C_f^{1/2}·Q_t / (0.05·τ*_form·Q)`**.
  - **g cancels** in S. B ∝ g^{−1/2}. H has no g.
  - This matches the e-book's stated proportionalities, and Dong et al. 2019 eq. 19c with m = n_R = 0.
- **Gravel (Parker 1979, `q* = 11.2·τ*^{1.5}·(1 − 0.03/τ*)^{4.5}` at τ* = 0.0487):** φ ≈ 1.62×10⁻³, so S ≈ 109·Q_t/Q
  at Cz = 10 and R = 1.65 [I].
- **The diffusion form [I]:** high-stage Meyer-Peter–Müller (`q* = 8τ*^{3/2}`) plus Chézy gives
  `q_t = (8·C_f^{1/2}/R)·q_w·S`, the linear diffusivity of the Paola et al. 1992 family. The exact printed form was not
  read.
- **Check [I]:** Mississippi, Q_bf = 3×10⁴ m³/s, an assumed bankfull sand load Q_t ≈ 1 m³/s (mean sand flux
  8.65×10⁶ m³/yr ≈ 0.27 m³/s [V, Nittrouer 2012], concentrated in floods), C_f = 0.0045 so Cz = 14.9, τ* ≈ 2.7:
  S ≈ 2.5×10⁻⁵ against the measured 4.5×10⁻⁵.

### 3.2 Variable Shields number with bank grain size — Dong et al. 2019 [V]
*Roles of bank material in setting bankfull hydraulic geometry as informed by the Selenga River delta, Russia.*
Water Resour. Res. 55: 827–846, doi:10.1029/2017WR021985.

- **Shields relation (14a):**
  `τ*_bf = 932.9·S^{0.517±0.036}·D*_bed^{−0.907±0.028}·D*_bank^{−0.184±0.073}`, with `D* = D·(Rg/ν²)^{1/3}`.
- **Resistance (16):** `Cz = 2.53·S^{−0.19}`.
- **Transport (17):** Engelund–Hansen, `q_t = 0.05·Cz²·√(RgD)·D·τ*^{2.5}`.
- **Slope (19c, read through the PDF's sign glyphs and checked against its exponents):**
  **`S = [R·(Q_tbf/Q_bf) / (α_EH·a_R·b·D*_bed^{n1}·D*_bank^{n2})]^{1/(1+m−n_R)}`**, which gives
  **`S ∝ Q_bf^−0.75·Q_tbf^0.75·D_bed^0.68·D_bank^0.14` (20c)**.
  The companion relations: `B ∝ Q^0.69·Q_t^0.31·D_bed^0.14·D_bank^0.33`, `H ∝ Q^0.36·Q_t^−0.36·…`.
- **Gravity:** explicit, through D*.
- **Data:** n = 204 (Selenga, UK gravel rivers, the middle Fly, Siret, Llano). S from 2×10⁻⁵ to 2.2×10⁻²; D_bed
  0.03–176 mm; D_bank 0.005–6.2 mm; H_bf 0.62–16.1 m. Regression fit (major-axis); R² = 0.93 for τ*_bf.
- **Caution:** this is the same variable-Shields family as Li et al. 2015, which the project's bench refuted (B340). Test it
  on the bench before trusting it in extrapolation.

### 3.3 The threshold-limited channel's own transport slope [I]
The game's fine-bed law (Dunne & Jerolmack 2020, Sci. Adv. 6: eabc1505) [V] reads `W = Q·S/(C_f·g^{1/2}·(1.2τc/(ρg))^{3/2})`
and `H = 1.2τc/(ρgS)`. Their **C_f is the dimensionless Chézy U/u***: 8.69 for gravel, 11.12 for fine beds. Fine beds
take τc = 8 Pa (sand–clay banks).

- The bed at this shear carries Engelund–Hansen load at **`τ*_bf = 1.2·τc_bank/(ρ·R·g·D_bed)`**.
- Then **`S_t = R·Q_t/(0.05·Cz·τ*_bf·Q) = ρ·R²·g·D_bed·Q_t / (0.06·Cz·τc_bank·Q)`**. Gravity is explicit.
- **Check:** D = 0.2 mm, τc = 8 Pa, Cz = 11.12, Q_t/Q = 3×10⁻⁵ give τ* = 2.97, S = 3.0×10⁻⁵, H = 33 m, U = 1.09 m/s and,
  at Q = 3×10⁴, W ≈ 840 m. That is close to the Mississippi's 20–30 m and 533–945 m.
- **Warning:** under this law **H depends only on τc and S**. A 90 m³/s river at the same S is just as deep, ~2.5 m wide.
  So the small river's slope must come from its own Q_t/Q, which is larger for small steep catchments; H = 3 m needs
  S ≈ 3.3×10⁻⁴. **The closure needs a bankfull bed-material flux Q_t per reach.**

### 3.4 Use in the chain [I]
- **Where a reach is in backwater** (bed below the receiving level, i.e. x < H_n/S_n):
  - Do not feed its ground slope to a normal-flow law.
  - Take the formative slope from the **transport slope** (3.1–3.3) if Q_t is known. Otherwise take the **friction slope
    of the last upstream reach outside the backwater zone**, which Lamb 2012 shows the bankfull flow keeps nearly to the
    mouth.
  - Take that reach's **width, held**, and its bankfull area. Put the bed at `z_level + S_f·x − H_bf`.
  - Then solve GVF over that channel for the other discharges. That gives M1 at low flow and M2 at floods; the drawdown
    is ≤ 0.5·h_n/S.
- **Possible ground defect.** Real lower-backwater gradients are 2–5×10⁻⁵, only ~3× below the normal reach (Wahbi &
  Blum). A ground at ≤ 1×10⁻⁵ over a large river's L_b may be the macro solve's deposit flattening the delta top, not a
  real backwater. Worth measuring.

---

### 4. Check data

| River | L_b | S | H | W | Q_bf | Source |
|---|---|---|---|---|---|---|
| Lower Mississippi | starts ~RK 650 (bed < sea level); ~500–600 km at low flow; up to 700 km | 4.5×10⁻⁵ (lower 500 km); the bed is flat to adverse in the lower 200/35 km | 10–30 m (H40 to ~50 m) | depth-averaged 533 m, top 945 m (mean, lower 500 km); 520 m at Head of Passes; 900 m mean in backwater | ≈3×10⁴ m³/s (2-yr) | Lamb 2012, Nittrouer 2012 [V]; Fernandes preprint [V] |
| Lower Mississippi — drawdown | ≤ ~200 km in historical floods (340 km for 1927) | — | — | — | 3.5×10⁴ → ~150 km | Lamb 2012 [V] |
| Lower Trinity, TX | ~50 km | — | depth ×1.95 over the first 28 km | 70 m mean; −44 % | ~900 m³/s, constant | Smith et al. 2020 [V abstract]; AGU 2015 [S] |
| Huanghe (Lijin) | 21–54 km | 8.8×10⁻⁵ to 1.0×10⁻⁴ | 2–5 m | — | — | Ganti et al. 2014 [V] |
| Teshio, Japan | 20 km | 3×10⁻⁴ | 6 m | — | — | Nittrouer 2012 [V] |
| Irrawaddy, Niger, Paraná, Indus | 300–400 RK | lower backwater 2–5×10⁻⁵; normal reach < 1×10⁻⁴ | — | belt/channel width 4.40 upper, 1.26 lower | — | Wahbi & Blum 2023 [V] |
| Selenga delta | normal flow in orders 1–5 | falls ~10× down-delta | H_bf 0.62–16.1 m (whole dataset) | width falls with order | — | Dong et al. 2019 [V] |

**Not found at source in this pass:**
- Lower-Mekong, Rhine and Yellow River width/depth series along their backwater zones. Gugliotta & Saito's ESR paper
  holds the Mekong and Changjiang series; Fernandes 2016 holds the Rhine belt widths.
- Wright & Parker 2005: J. Hydraul. Res. 43(6) 613–620 and 621–631 [S]. A generic large sand-bed river to the sea:
  downstream fining under progradation, sea-level rise and subsidence. Not a backwater-width source.
- Parker 1978 Part I (the sand–silt river): its ε is not confirmed. The **1.2 = 1 + ε, ε ≈ 0.2** form is Part II, the
  gravel river.

### 5. Flags
- Every backwater model reviewed holds the width; **the width's behaviour has no law**.
- Lamb's "bankfull ≈ uniform-flow discharge" is shown for one river (the Mississippi).
- The Trinity numbers are from conference abstracts. The ESPL paper's own numbers were not read; it is paywalled.
- The sign of Bresse's printed form needs checking before it is coded.
- Dong 2019 is a regression; the C_f in Dunne & Jerolmack is a Chézy number, not Parker's C_f.

---

## Pass 6 — R3: a river's free surface from its hydraulics (research pass 6, 2026-12-02)

Tags: **[V]** read at source (the PDF's own text); **[S]** abstract or citing paper only; **[M]** standard result, not re-read; **[I]** my own computation or inference.
Scratch: the extracted texts are in `scratchpad/txt/`, and the computations are in `scratchpad/scripts/lab_fits.py` and `rivers.py` (absolute: `/private/tmp/claude-501/-Users-maxim-Projects-my-voxeldust/71a9bcde-3db1-4ec9-ad52-99e13678e9e1/scratchpad/`).

### 0. Bottom line
- **The pattern has a law.** Its scale and motion follow linear gravity-capillary wave theory on a sheared current, with g and γ explicit. This was checked in flumes and in two gravel rivers. When the surface speed U0 exceeds c_min = (4gγ/ρ)^¼ (0.231 m/s on Earth), **stationary waves** dominate. These waves are fixed to the bed, at wavenumber k0. Below c_min, only non-dispersive patterns remain; they are carried at about U0 and are about one depth across.
- **The amplitude σ has no law.** The authors say so verbatim (Dolcetti 2016). The usable form is a **named flume calibration**: the steepness k0σ. In the gravel flume it is 0.0175, scattering by a factor of 1.19 either way. In the sphere flume it is 0.043, scattering by 1.38. The two beds differ by a factor of 2.5.
- **Taylor's frozen turbulence does not hold at the surface.** Only the turbulence-forced part (and foam) moves with the current. A flow map applied to the whole pattern would be physically wrong.
- The savanna creek (a) and the plain channel (c) are below c_min. Their surface is flat to within about 0.1 mm, so the wind's ripples (today's rule) are their surface. The gully (b) and the savanna river (d) carry stationary waves. Their wavelengths are about 0.9–1.1 m for (b) and 0.2–0.9 m for (d).

### 1. Sources

**Dolcetti, Hortobágyi, Perks, Tait & Dervilis 2022**, WRR 58, e2022WR032829 (CC-BY) **[V]**. I checked eq. 8's layout algebraically from eq. 6 at ω = 0, θ = π, because the PDF text is garbled there.
- (3) the advected patterns: ω ≈ Ω_A = **k·U0**.
- (4) the intrinsic frequency: Ω_i = √(gk·(1+B)/B·tanh kd), where **B = ρg/(k²γ)**.
- (5) the linear shear profile: U(z) = (m z/d + q)U0, with q = 1 − m. Its depth mean is (1 − m/2)U0, so **m = 2(1 − α)**.
- (6) the waves on the sheared current: **ω = [1−β]Ω_A ± √([βΩ_A]² + Ω_i²)**.
- (7) **β = (m/2)·tanh(kd)/(kd)**.
- (8) the stationary wave: **k0 d = [m + (1/F²)(1+B)/B]·tanh(k0 d)**, with F = U0/√(gd).
- (9) the deep limit (Teixeira 2019): **λ0/d = 2πF²/(1 + mF²)**.
- Field data: the River Sheaf (9.25 m wide, S ≈ 0.011, coarse gravel, 0.29–5.14 m³/s, width/depth 19–132) and the River Calder (5 m wide, S ≈ 0.013, width/depth 7–26). The observed wavelength matched λ0 ("a characteristic wavelength λ0 that matched the theoretical wavelength of stationary waves"). The paper used α = 0.83, i.e. m = 0.34.

**Dolcetti, Horoshenkov, Krynkin & Tait 2016**, Phys. Fluids 28, 105105 **[V]**.
- (9) Lighthill's form: **k0·I₋½₋ₙ(k0H)/I½₋ₙ(k0H) = (g + γk0²/ρ)/U0²**, for the power profile U = U0(z/H)ⁿ.
- (8) **c_s = √(g/k + γk/ρ)**, whose minimum is c_min ≈ 0.23 m/s.
- The flume: 25.4 mm spheres; H 40–101 mm, S 0.001–0.006, U0 0.19–0.60 m/s, F 0.30–0.68, Re 8×10³–5.9×10⁴, H/d 1.6–4.0, σ 0.05–2.03 mm.
- Verbatim: "A clear empirical relationship that describes the dependence of σ from the flow characteristics could not be found."
- With U0 above c_min, the correlation oscillates with a period of about 2π/k0. The frequency spectra decay roughly like ω̂⁻⁵ (ω̂ = ω/k0U0). The decay is slower at higher F, i.e. a rougher surface.
- ⚠ σ is each probe's variance in time, with the trend removed per 10 s segment. A pattern that does not change in time is therefore excluded from σ.

**Dolcetti & García Nava 2019a**, JHR 57(2):211–226, the accepted manuscript **[V]**. Same flume.
- (11) the spread of directions: **exp{b[cos(θ−π)−1]}**, with b = 1.0–1.9 (mean 1.4, ±20 %).
- (17) **G0 = c0(k0)/U0 = [I₋½₋ₙ(k0d)/I½₋ₙ(k0d)·tanh k0d]^½**.
- (18) the radial waves at |k0|: **Ω(k0,θ) = k0[U0G0cosθ + c0(k0)]**. This is 0 at θ = π (against the flow).
- (19) the waves along the flow: Ω ≈ kₓU0 + kc0(k).
- (20) the non-dispersive patterns: **Ω0 = kₓU0**.
- Table 1: **k0σ = 0.030–0.081**.

**Horoshenkov, Nichols, Tait & Maximov 2013**, JGR-ES 118:1864–1876 (CC-BY) **[V]**.
- The flume: gravel with D50 4.4 mm; 16 runs; S 0.001–0.004, D 40–100 mm, D/ks 1.51–8.46, σ 0.11–0.97 mm.
- (4) **W(ρ) = exp(−ρ²/σw²)·cos(2πρ/L0)**, with L0 0.07–0.30 m.
- σ "depends almost linearly with the depth-averaged velocity and flow depth". No equation was fitted.
- ⚠ Nichols 2016 lists different velocities for the same runs: 0.26–0.74 m/s against 0.17–0.57 m/s. This is unresolved.

**Nichols, Tait, Horoshenkov & Shepherd 2016**, JHR 54(5):516–526 **[V]**.
- (8)/(9) the oscillon: **f ≈ (1/2π)√(g/((1.5N+1)σ))**, with **N ≈ 28 fitted**.
- f0 = Us/L0.
- The bursting period: **f_B = Us/(D·N_B)**, with N_B 2.25 (1.5–3.0; Nezu & Nakagawa).
- Data: D/D50 9–23, F 0.31–0.75, Re 1.7–6.7×10⁴.
- [I] My test on the sphere flume, putting L0 = λ0 into eq. 9: the measured σ is 1.5–3.8 times the prediction. N = 28 does not carry over to that bed.

**Muraro, Dolcetti, Nichols, Tait & Horoshenkov 2021**, JHR 59(1):1–20 (CC-BY), a review **[V]**.
- (1) Brocchini & Peregrine's numbers: **F_BP = q/(2gL)^½, We_BP = ρq²L/(2T)**. Their thresholds 0.155 and 0.5 correspond to bulk **F = 2.92** and **ρU²D/T = 177.8**, with q = 0.075U and L = D.
- (4) the stationary wave: c_i(k) = −U0cosθ. It exists only when U0 > 0.23 m/s. The wave with its crest across the flow needs **c_min < U0 < √(gD)**.
- (14) a feature followed at the surface speed: **η(x=U0t,t) = A cos[k0U0(t−t0)]**.
- Taylor's hypothesis fails at the surface (Savelsberg 2006).
- "no clear relation between the standard deviation of the surface depth and the Froude number". Higher F gives a rougher surface. Region 3 (most rivers) is "almost unchartered" by laboratory data.
- Boils of the first kind form behind bedforms.

**Berhanu & Falcon 2026**, arXiv:2605.13654, a preprint **[V]**. A jet-stirred tank with **no mean flow**; σU 0.65–11 cm/s, L ≈ 8 cm.
- (1) **ση ≈ K·σU**, with K = 0.02 s.
- (2) **ω = √(gk + γk³/ρ) ± kσU**.
- (3) Sη(k) ∝ k^−2.5 for λ of 1–10 cm.
- (8) the passive hydrostatic response η ≈ p/(ρg), with the transfer function k²S_P/ρ²|ω² − gk − γk³/ρ + 2iωδ|².

**Yokojima & Nakayama 2002**, JSCE 712:57–72 **[S, abstract]**. A DNS at Re_τ 180 and subcritical F: the "amplitude of the free-surface fluctuation increases as the square of the Froude number".

**Kennedy 1960**, Caltech PhD thesis **[S]**. Stationary waves have **λ = 2πV²/g** and break at a height of **0.142λ**.

The linear bed-forcing amplitude **a/b = 1/[cosh kh − (g/kU²)·sinh kh]**, which resonates at the stationary condition (the basis of Kennedy 1963), is **[M]**.

**Second-hand or unreachable:**
- Savelsberg & van de Water 2009, JFM 619 **[S]**: the gradient spectrum goes as k⁻⁶. Berhanu calls it the elevation exponent; the two disagree.
- Smolentsev & Miraghaie 2005 **[S]**: supercritical flow; σ rises with F; cells move a few percent faster than U.
- Noss et al. 2020, JHR 58(3):471 **[S]**: roughness is linear in u* in flume and stream. No equation was reachable (paywall or captcha).
- Legleiter et al. 2017, JGR-ES 122:1715 **[S]**: Horoshenkov's model scaled up to a river was "too wide and smooth" and underestimated the slopes.

**Renderers (Q4):**
- Vlachos 2010 [V, earlier pass]: a technique, with no code.
- *Waterways* (Godot 3, **MIT**; Godot-4 .NET port, MIT) [S]: bakes flow and foam maps from the river's curve.
- Proland's river plugin (Yu et al. 2009) [S]: dual GPLv3/commercial, so it is outside B106's MIT/Apache rule.
- Crest: MIT [S, earlier pass].

All of these give only the advection along the current.

### 2. The four rivers (Earth: g 9.81, γ 0.0728 N/m, ρ 998) [I]

The settings behind the numbers:
- α (the surface speed over the mean) is 0.80–0.90 for sand and silt.
- For the gully, α comes from the log law on Ferguson's VPE, with D84 = 2·D50. This gives U/u* 5.1–7.3, u* 0.15–0.21 m/s, an implied S 0.007–0.015 and α 0.68–0.75. I also used the reading α = 0.85.
- For sand, U/u* is 10–20; for the savanna river it is 15.

| | (a) creek | (b) gully | (c) plain | (d) savanna river |
|---|---|---|---|---|
| H; U | 0.20 m; 0.17 m/s | 0.33; 1.07 | 0.03–0.06; 0.05–0.10 | 1.5; 0.5–1.0 |
| Bulk F; U0 (m/s) | 0.12; 0.19–0.21 | 0.60; 1.26–1.58 | 0.09–0.13; 0.06–0.12 | 0.13–0.26; 0.56–1.18 |
| U0 vs c_min 0.231 | below | above | below | above |
| Brocchini–Peregrine region | 0 (We 79) | 3 (We 5 180) | 0 (We 1–8; Re_BP 110–450, at the viscous line) | 3 (We 5 100–20 600) |
| λ0 = 2π/k0, eq. 8 | none | **0.90–1.12 m** (k0H 1.9–2.3; irrotational 1.06–2.13 m) | none | **0.20–0.22 m** (U 0.5) to **0.78–0.86 m** (U 1.0) |
| σ: steepness 0.0175 (0.043) | — | 2.5–3.1 mm (6.2–7.7) | — | 0.5–0.6 mm (1.3–1.5) to 2.2–2.4 mm (5.3–5.9) |
| σ: 2.9·u*²/g, gravel flume | 0.02–0.09 mm | 6.3–12.9 mm | ≤ 0.03 mm | 0.33–1.3 mm |
| Slope rms of the k0 band | — | 0.0175–0.043 (1.0–2.5°) | — | same |
| Motion | advected patterns ~H across, at U0 | stationary waves; radial waves at wavenumber k0 at 8 rad/s (θ = 90°) and 15–16 rad/s (θ = 0); a floating particle sees U0/λ0 ≈ 1.4 Hz; boils every 0.3–0.8 s | mirror-flat | stationary waves; boils every 2–8 s (N_B·H/U0), ~H across |
| Breaking bound (height ≤ 0.142λ) | — | σ ≤ 45–56 mm | — | σ ≤ 10–43 mm |
| Inside the data? | U0 like Dolcetti's run 1 (0.19 m/s, σ 0.05 mm), but 5× deeper and on sand | F and H/D84 (2.75–5.5) inside; H 3× deeper; **Re 3.5×10⁵ outside** (lab ≤ 6.7×10⁴); region 3 uncharted | **outside** (Re 1.5–6×10³; very shallow) | **far outside**: H/D50 3 000–5 000, F under the lab's 0.3, Re ~10⁶; only λ0 has field support (gravel) |

### 3. Recommendation

1. **THE PATTERN'S SCALE (law):** k0 by Dolcetti 2022 eq. 8. It uses m = 2(1 − α) from the game's own α, and B from the body's liquid γ and ρ, with g explicit.
   - Stationary waves need c_min(g) = (4gγ/ρ)^¼ < U0.
   - The wave with its crest across the flow needs F0 < 1.
   - On another body: c_min ∝ g^¼ and λ0 ∝ U0²/g.
2. **THE MOTION (law), three families:**
   - (i) The stationary waves, θ = π: **ω = 0**. Their phase is fixed to the bed and is never advected.
   - (ii) The radial waves at |k| = k0, spread by exp{b[cos(θ−π)−1]} with **b = 1.4** (Dolcetti & García Nava's flume, a named calibration). Their frequencies follow eq. 18.
   - (iii) The turbulence-forced patterns, **ω = k·U0**, about H across. Only these, and the foam, move with the current.
   - Below c_min, only family (iii) exists.

   Each family maps onto `sea_waves`' bands and its pixel filter exp(−(k·foot)²/12). The direction set follows the local current, as the eye's wind does today.
3. **THE AMPLITUDE (a named calibration, not a law):** σ = s/k0, so the slope variance of the k0 band is s².
   - **s = 0.0175**: the gravel flume of Horoshenkov 2013 and Nichols 2016 (natural gravel, D/D50 9–23, F 0.31–0.75).
   - 0.043 (the sphere bed) is an upper reading.
   - I prefer the steepness to 2.9·u*²/g for three reasons: it scatters less within each bed, it is tied to the pattern itself, and it stays under the 0.142λ breaking bound.
   - Below c_min, σ is too small to see (≤ 0.1 mm). The wind's ripples (today's rule) draw the surface there.
4. **THE GLINT:** use the drawn k0 band plus its hidden variance, then today's unresolved wind variance (Cox & Munk). The turbulence's own short-wave tail in rivers has no law, so register it.
   - Do not import the tank's k^−2.5 spectrum. [I] By my estimate it would give a slope rms up to about 35σ.
5. **ADVECTION (renderer):** a Vlachos-style two-phase flow map, or Waterways' MIT bake as the reference, used for family (iii) and the foam only.
   - [I] Along the line, exact advection is possible as F(τ(s) − t), with τ(s) = ∫ds/U0. This leaves only the cross-section shear to be reset by the two-phase period.
6. **BOILS** (for the savanna river (d) and the gully (b)): period N_B·H/U0 with N_B 2.25 (1.5–3.0), about H across [S via Nichols]. A design reading only.

### 4. Open questions
1. No predictive σ law exists. The beds differ by a factor of 2.5, the bed dependence is unknown, and region 3 (the gully and the savanna river) is uncharted at their Reynolds numbers.
2. A fixed probe's σ excludes the pattern that does not change in time. The real spatial roughness is therefore underestimated by an unknown amount.
3. The slope variance of short and capillary waves in rivers is unmeasured.
4. Sand rivers (dune forcing and boils) have no surface data.
5. Horoshenkov 2013 and Nichols 2016 disagree on the velocities for the same runs.
6. Each body's liquid needs its own γ and ρ.
7. Wakes behind boulders follow the same stationary law: c_i(k) = U0|cosθ| [M]. Their amplitude has no law beyond the 0.142λ breaking bound.

---

## Pass 7 — Sheltered water's glint roughness: research (2026-12-03)

**Tags:**
- **[V]** read at source (the PDF's own text).
- **[S]** abstract, search snippet or a citing paper only.
- **[M]** standard result, not re-read.
- **[I]** my own computation or composition.

**Scratch** (under `/private/tmp/claude-501/-Users-maxim-Projects-my-voxeldust/71a9bcde-3db1-4ec9-ad52-99e13678e9e1/scratchpad/`):
- extracted texts: `sw_txt/`
- the onset solve: `sw_scripts/onset.py`
- the cases: `sw_scripts/cases.py`

### 0. Bottom line
- **Wind waves have a threshold set by a law.** Donelan & Pierson's 1987 balance of growth against viscous decay gives it, with g, γ, ρ_f, ν_f, ρ_a and ν_a all explicit. Hayes et al. 2013 applied it to Titan. For fresh water on Earth it gives **U10_th ≈ 1.7–2.0 m/s** (u*_th 5.4–6.5 cm/s). Below the threshold the surface is a **mirror**, with slope variance ≲ 10⁻⁷ (Paquier 2016).
- **The sheltering removes the stress, not just the waves.** In the lee of a canopy edge or bank the air separates and reattaches at x_r ≈ 2.6 h (canopy) to 6.2 h (solid step). It reaches equilibrium only after ~50 h (Markfort). Under crowns the wind decays exponentially (Harman & Finnigan). Narrow water (W < x_r) gets almost no stress.
- **Fetch matters only above the threshold.** No metre-scale law for mss against fetch was found at source.
- Cox & Munk's 0.003 floor is a regression intercept over the open sea, about 10⁴ times the variance of glassy water. Their slick fit is rougher than the clean fit below 2.6 m/s, so it cannot stand for calm water.

### 1. Onset (Q1)
**Hayes, Lorenz, Donelan et al. 2013**, Icarus 225:403–412, applying Donelan & Pierson 1987 **[V]**:
- (2.1) **c² ≈ γk/ρ_f + g/k**; c_min = (4γg/ρ_f)^¼ at k_min = √(gρ_f/γ).
- (2.6) **(β_g/ω) = 0.194 (ρ_a/ρ_f)[(U_{λ/2}/c)cos(χ−χ̄) − 1]²**. It is defined only where (U_{λ/2}/c)cos > 1 and is zero otherwise. U_{λ/2} is the wind at height π/k.
- (2.5) **β_ν/ω = 4ν_f k/c**, the viscous decay.
- (2.3) **U(z) = (u*/κ) ln(z/z₀)**, with κ = 0.41.
- (2.4) **z₀ = α_c u*²/g + 0.11ν_a/u***, with α_c = 0.0144 (Garratt 1977).
- The threshold is where growth equals decay.
- "The dimensionless constant 0.194 has been experimentally found to be valid over a range of liquid temperatures … and … under Martian atmospheric conditions" (Donelan & Plant 2009; Banfield 2012).
- Their results: sea water 1.5–2 m/s; Titan 0.4–0.7 m/s.

**[I] My solve** (Earth, fresh water, onset.py):

| Water temperature | 0 °C | 10 °C | 20 °C | 30 °C |
|---|---|---|---|---|
| **U10_th** (m/s) | **2.02** | **1.87** | **1.75** | **1.66** |
| u*_th (cm/s) | 6.5 | | | 5.4 |
| U(1 m) (m/s) | 1.65 | | | 1.36 |
| U(3 m) (m/s) | 1.83 | | | 1.50 |

**Checks:**
- **Foroughan, Lemmin & Barry 2022**, J. Limnol. 81 (Lake Geneva) **[V]**: a threshold of "U ≈ 1.5 m s–1", measured 3 m above the water.
  - Below it: "the surface was smooth, no well-developed GCW".
  - Just above it: patchy, and "smooth slicks still covered a significant part".
  - Under 6 m/s, slicks are found "on most water bodies".
- **Donelan & Plant 2009**, JGR 114:C07012 **[S]**:
  - Temperature and current shift the threshold in wind speed, but not in u*.
  - "Changes in fetch of as much as a factor of 2 had no discernible effect".
- **Kahma & Donelan 1988**, JFM 192:339 **[S]**: the inception u* is about 2 cm/s, extrapolated from exponential growth.
- **Paquier, Moisy & Rabaud 2016**, PRF 1:083901, Table I **[V]**: outdoor water thresholds are 0.85–2 m/s; lab thresholds are 1.5–3.4 m/s.

**Below the threshold**, Paquier 2016 **[V]**, measured over a tank fetch ≤ 1.1 m:
- (4) **ζ_rms ≃ K(ρ_a/ρ)^½ u*^{3/2} Λ_y/√(gν)**, with K ≈ (3±1)×10⁻⁴; water sits lower.
- The fit is ζ_rms/u*^1.5 = 1.9×10⁻⁷ν^−½ (SI), with Λ_x ≈ 200 mm and Λ_y ≈ 75 mm.
- Above the threshold, ζ²(x) ∝ exp(βx), with "β ≃ 0 below the wave onset … approximately linear increase of β with U_a above".
- [I] For u* of 1–5 cm/s, ζ is 0.2–2 µm and the slopes are 10⁻⁵–2×10⁻⁴, so **σ² ≲ 4×10⁻⁸**.

**Field readings, quoted by Hayes [V], originals not read:**
- Titan's lakes give a glint rms of 0.15°, read as a "complete lack of wind wave activity".
- Walsh 1998 measured an rms of ~4° at U10 ≈ 1.6 m/s on the ocean (Ka-band filtered).

### 2. Fetch (Q2)
No law for mss against fetch at metres to tens of metres was found at source. What holds:
- **The onset does not depend on fetch.** Donelan & Plant 2009 [S] show this. Paquier 2015 (Phys. Fluids 27:122103) [V] says the wrinkles are "essentially independent of" fetch.
- **Above the onset, growth with fetch is exponential, then saturates.** Paquier 2015 [V]: "spatial growth is approximately exponential at small fetch", followed by nonlinear saturation.
- **Waves at short fetch are steeper.**
  - Caulliez, EGU 2008 abstract [V]: the dominant-wave mss peaks at wavelengths of 10–40 cm.
  - Caulliez, Makin & Kudryavtsev 2008, JPO 38:2038 [S]: "higher steepness".
  - So Cox & Munk is not clearly an overestimate once the onset is passed.
- JONSWAP's fetch laws [M] cover the dominant gravity waves only. For a small water body, the fetch of the **stress itself** dominates (§3).

### 3. Sheltered wind (Q3)
**Markfort, Resseger, Zhang, Porté-Agel & Stefan 2012**, AMS 20th BLT extended abstract 7.5 **[V]**, with Markfort et al. 2010 WRR 46:W03530 [S]. The numbers come from a wind tunnel and a Minnesota lake.

Reattachment distance x_r/h_c:

| Setup | x_r/h_c |
|---|---|
| Canopy edge ("Canopy-BFS": tunnel canopy, LAI 1.0, a = 10 m⁻¹) | **2.6** |
| Solid step | **6.2** |
| Canopy patch | 8.2 |
| Solid block | 4.6 |
| Stable air | up to 11 |

- Recovery: "shear stress recovers after 40 to 60hc or a nominal distance of 50hc".
- 90 % of τ₀ is reached at ~30 h behind a solid step and at 70–80 h behind a canopy.
- An aerial photo shows the windward water "flat (no waves) … approximately 3hc" from the shore.
- For a lake (6): **W_str = (2/π)cos⁻¹(x_τ/D) − (2x_τ/(πD²))√(D²−x_τ²)**, with x_τ ≈ 50h_c. It is less accurate for D < ~100 h_c.

**Under the crowns: Harman & Finnigan 2007**, as written by Bonan et al. 2018, GMD 11:1467 **[V]**:
- **u(z) = u(h)exp[(z−h)/(l_m/β)] = u(h)exp[−η(1−z/h)]**
- **η = 0.5c_d(L_T+S_T)/β²**
- **l_m = 2β³L_c**, **L_c = (c_d a)⁻¹**, **h−d = β²L_c**
- Constants: c_d = 0.25 and β_N = 0.35.
- For sparse canopies: **β_N = [c_β + 0.3(L_T+S_T)]^½ ≤ 0.35**, with c_β = k²[ln((h+z₀m)/z₀m)]⁻² and z₀m = 0.01 m.
- Observed η is 2–4. Bonan floors the speed at u ≥ 0.1 m/s. The theory is "developed for dense canopies".

**Forest cutblocks: Flesch & Wilson 1999**, AFM 93:229 **[S, snippet]**:
- The blocks were 1.7 h and 6.1 h wide.
- Near the upwind edge the wind is ~20 % of the open value.
- The shelter lies "within three tree heights".

**The game's chain** (`try_trees.rs`, Raupach 1994): U_h = 0.43 U10 at h = 15 m, and 0.53 U10 at h = 25 m.

### 4. Films and flow (Q4)
**Cox & Munk 1954** [M]:
- Clean: σ² = 0.003 + 5.12×10⁻³U ± 0.004. Slick: σ² = 0.008 + 1.56×10⁻³U ± 0.004. U is the wind at 12.5 m; the slicks were artificial oil slicks.
- [S]: the slicks reduce the mss "by a factor of two or three".
- [I]: the slick fit exceeds the clean fit below 2.6 m/s. So both are regressions over their data, not laws for calm water.

**Films raise the onset:**
- Hayes [V]: Kelvin–Helmholtz predicts the thresholds "for highly viscous and/or contaminated liquids".
- Alpers & Hühnerfuss 1989 [S] describe the damping by films.
- Foroughan 2022 [V] shows slicks persisting just above the onset.
- No law gives the slick fraction; register it as open.

**Flow roughness** (my R3 pass, `r3_surface_research.md`, [V] there):
- c_min = (4gγ/ρ)^¼ = 0.231 m/s.
- Below c_min, the surface is flat to about 0.1 mm (Brocchini–Peregrine region 0).
- Above it, stationary waves form at λ₀ by Dolcetti 2022 eq. 8. Their steepness s = 0.0175 is a gravel-flume calibration (0.043 an upper reading). The k₀ band's σ² is therefore s².

### 5. The three cases [I] (cases.py; 20–30 °C water, U(1 m)_th 1.36–1.43 m/s)

| | (a) creek 4 m, trees 15 m / 10 m, 3 m/s | (b) gully 7 m, closed conifer 25 m, 4 m/s | (c) river 30 m, open woodland, 3 m/s |
|---|---|---|---|
| U_h | 1.29 m/s | 2.11 m/s | 1.29 m/s |
| Canopy law, u(1 m) | PAI 1–2 → 0.10–0.50 m/s | PAI 5–9 → ≤ 0.016 m/s (law); observed η 2–4 → 0.05–0.31 m/s | 0.10–0.50 m/s |
| Lee shelter | Bank + grass h 1–1.5 m: x_r 2.6–9 m ≥ W | W/h 0.28 ≪ x_r 65 m | Bank trees: x_r 39 m > W. A bank only (h ~3 m): lee 8–19 m calm, the rest at a fraction of τ₀ |
| Bound with no trees (open grass z₀ 0.03 m) | U(1 m) 1.61 m/s, but inside the separation | — | 1.61 m/s along the reach, i.e. marginal |
| Ripples? | **No** (τ ≈ 0) | **No** (u* ≤ 1.4 cm/s against 5.4–6.5) | **Mostly no.** Cat's paws in gusts with the wind along the reach |
| Wind σ² | ≲ 4×10⁻⁸ | ≲ 4×10⁻⁸ | 0, or about **0.013** inside rippled patches (Cox & Munk at the equivalent 1.97 m/s over water) |
| Flow σ² | U₀ < c_min: about 10⁻⁵ at most (bound) | Stationary waves, λ₀ ~1 m: **3.1×10⁻⁴** (1.8×10⁻³ upper); region 3 unmeasured | k₀ band 3.1×10⁻⁴ if U₀ > 0.23 m/s |
| Today's rule | 0.0184 | 0.0235 | 0.0184 |

Data ranges:
- The onset law: lab and field water from 0–35 °C; Mars-type air.
- Markfort: a wind tunnel plus one ice-covered lake; field lakes for x_τ.
- The canopy profile: dense canopies; sparse canopies "largely untested".
- Paquier: tank δ of 15–20 mm.

### 6. Recommendation: the law set in place of Cox & Munk on sheltered water

1. **The wind at the water:**
   - Start from the game's chain to U_h.
   - Under crowns: Harman & Finnigan's profile, with c_d 0.25, β_N 0.35 and the sparse β_N form (CSIRO calibrations, via Bonan 2018).
   - Across a body of width W in the lee of an edge of height h: **no stress for x < x_r**, with x_r 2.6 h behind a canopy and 6.2 h behind a solid bank. The stress then recovers to equilibrium by ~50 h (Markfort, tunnel plus Minnesota field).
   - For lakes with D > 100 h: W_str (eq. 6).
   - All of these are geometric ratios with no g, so they hold on any body.
2. **The onset gate:** Donelan & Pierson's balance on the body's g, γ, ρ_f, ν_f, ρ_a and ν_a.
   - Named calibrations: 0.194 (Donelan & Pierson 1987; Donelan & Plant 2009), α_c 0.0144 (Garratt), 0.11 (Nikuradse), κ 0.41.
   - Below the threshold: wind σ² = 0 (wrinkles ≤ 4×10⁻⁸).
3. **Above the onset (interim, [I] composition):** Cox & Munk clean, at the open-water U12.5 that has the local u*.
   - The rippled fraction is where the instantaneous wind passes the onset. These are the cat's paws, which Foroughan observed as patches.
   - No intercept below the onset. **Drop the 0.003 floor on all water.**
4. **Add the flow's k₀ band** (R3) where U₀ > c_min.

### 7. Open questions
1. A law for mss against fetch at metres to tens of metres was not found at source. It is needed for winds above the onset.
2. The slick fraction has no law; slicks persist above the onset.
3. The wind along a 2h-wide corridor has no law found.
4. The exponential profile in trunk space (the secondary maximum) and near the ground.
5. A gust law for the patch fraction was not researched (Panofsky & Dutton [M]).
6. Not re-read at source: Donelan & Pierson's n and a short-wave spectrum (garbled in Hayes); Markfort's eq. 7 (garbled); Cox & Munk 1954 itself (Ifremer and eScholarship refused access).
7. The onset solve picks λ ≈ 18–28 cm as the first wave to grow, against 3.5 cm in tanks. This comes from the λ/2 reference height and does not move U10_th much; flagged.
