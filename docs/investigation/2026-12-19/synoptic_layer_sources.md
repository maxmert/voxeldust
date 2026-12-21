# The rain-made layers: a synoptic ascent law, the rain-out length, the depth (sources, 2026-12-21, B422 stage 2)

Read-only research, no repository file changed. Builds on `layer_clouds_sources.md` (same folder; its READ items are not
re-read here unless stated). **READ** = the text quoted was read in this pass (PDF text extracted locally); **ABSTRACT** = an
abstract or repository listing only; **SECOND-HAND** = quoted by another source that was read; **NOT READ** = title/citation
only; **DERIVED** = this note's own algebra, steps shown. LAW = published relation, constants physical. EARTH FIT = an
empirical coefficient, named with its body and value. Earth numbers are readings to check a law, never to tune it.

## 0. Bottom line

1. **No published law gives the raining air's ascent w_r per cell from season means with a stated coefficient.** What exists:
   (a) the Eady growth rate with Lindzen & Farrell's 0.31 — `σ_E = 0.31 |f| (∂u/∂z) / N`, which by thermal wind becomes
   `σ_E = 0.31 (g / (T N)) |∂T/∂y|` (f cancels; READ in Biddiscombe et al. 2026 eqs. 1, 5); (b) the QG omega-equation scale
   `w ~ f U U_z / N² = U·s` (s the isentropic slope; DERIVED from the omega equation, coefficient O(1) unstated); (c) the moist
   narrowing of ascent, `L_u/L_d = r^{1/2}`, `w_u/w_d ~ r^{-1/2}` (Zurita-Gotor 2005, READ; O'Gorman et al. 2018, READ), with
   r the moist/dry static-stability ratio. **The identification `w_r = σ_E·(z_t − z_b)`** (the warm-conveyor-belt air crosses
   its column in one Eady e-folding time) is DERIVED, not published; on Earth's winter storm track it gives **4.9 cm/s against
   the WCB definition's ≥ 600 hPa in 48 h (≈ ≥ 4–5 cm/s)** and σ_E⁻¹ = 1.8 days against that 2-day window.
2. **The raining share follows from the cell's own P by the condensation balance** once w_r and the top are fixed:
   `σ = P / (ε ρ̄ w_r Δq)`. Earth check: σ = 0.08–0.21 for Field & Wood's corrected cyclone-mean rain (2.0–5.4 mm/day), local
   rain ~1.05 mm/h; Earth's WCBs occupy a storm-track point 5–7 % of the time and carry > 60 % of DJF rain (Joos et al. 2023,
   READ; Pfahl et al. 2014 SECOND-HAND) → WCB-only σ ≈ 0.05–0.13. The ascent-area fraction `a_u = r^{1/2}/(1 + r^{1/2})`
   (≈ 0.33; the macroturbulent GCM's 0.28–0.35) is an UPPER BOUND on σ, not σ. This chain never reads the season-mean surface
   divergence (the prior note's failure where D_s ≥ 0 and it rains).
3. **The rain-out time in frontal layers is accretion by precipitation falling through, not autoconversion.** Khairoutdinov &
   Kogan's autoconversion at Korolev's 0.14–0.32 g/m³ gives τ = 1.3–4.4 days (55 cm⁻³) and 19–63 days (244 cm⁻³) — irrelevant.
   The collection kernel (READ) summed over the precipitation gives `τ_acc = 2 ρ_w D_eff / (3 E P_loc)` (DERIVED): 45 min at
   1 mm/h, and KK2000's accretion fit gives 50 min at the same rain (cross-check). With `P_loc = ε ρ w_r Δq`, **w_r cancels:
   `λ = 2 ρ_w D_eff / (3 E ε ρ_a Δq)`** (DERIVED) → **95 m** (warm-sector column, Δq 7 g/kg) to **200 m** (Korolev-like winter
   column, Δq 3.4 g/kg) against **Korolev's λ ≈ 117 m** and his cell depth 250–500 m. The plateau `LWC = β_ad λ` = 0.19–0.4 g/m³
   against Korolev's 0.14 mean / 0.32 layer-max mean. Since β_ad/Δq is ~1/(the saturation scale height), the plateau is nearly
   climate-independent — Korolev's "0.14 g m⁻³ independent of ΔZ" falls out.
4. **Top:** the inflow air's moist adiabat to its level of neutral buoyancy (slantwise ascent; Earth: WCB air reaches "levels
   close to the tropopause", READ). The condensation balance cannot also set the top here (it is used for σ). **Liquid depth
   (Korolev's 470/660 m) is NOT given by any of these**: it is the phase split, and the WBF glaciation time (Korolev et al. 2017,
   READ) needs the ice number N_i, which has no body-generic law (ice-nucleating aerosol) — MARKED gap.
5. **Ranking (§5):** (1) the Eady-time slab chain; (2) the moist QG-scale chain (same σ, λ, top; w_r ~ U_T²/(N L_d)·r^{-1/2},
   O(1) coefficient unknown; Earth 6.6 cm/s); (3) Field & Wood's WCB flux law (Earth fit c = 0.023 after the corrigendum);
   (4) σ = a_u (refused as σ: 2–5× Earth's WCB frequency).

## 1. The transient ascent that makes the season's rain

### 1.1 Earth's rain-making ascent (readings)
- **Joos, Sprenger, Binder, Beyerle & Wernli 2023** (WCD 4, 133–155, doi:10.5194/wcd-4-133-2023; READ discussion version 4,
  wcd-2022-38): "WCBs are strongly ascending airstreams in extratropical cyclones that are responsible for most of their
  precipitation"; identified as "trajectories that ascent at least 600hPa in two days"; they ascend "from the boundary layer in
  the warm sector of an extratropical cyclone to the upper troposphere (Wernli and Davies, 1997)"; "For a WCB to exert a
  substantial impact on the upper-level flow, it must reach levels close to the tropopause"; cloud bands "up to 3000km" long,
  "often intersected by embedded convection". Frequencies (CESM HIST, DJF, a trajectory within 100 km at t = 24 h): "frequency
  maxima in the storm track regions of ∼7% in the Northern and 5% in the Southern Hemisphere". Quoting Pfahl et al. 2014: "in
  DJF more than 60% of total precipitation is associated with WCBs in the main storm track regions" (SECOND-HAND).
- **Madonna, Wernli, Joos & Martius 2014**, J. Climate 27, 3–26, doi:10.1175/JCLI-D-12-00720.1 (ABSTRACT via repository
  listings): ~600 hPa in 2 days; more frequent in winter; ascend over the western ocean basins, 25–50° latitude.
- **Pfahl, Madonna, Boettcher, Joos & Wernli 2014**, J. Climate 27 (Part II, moisture origin and precipitation; NOT READ beyond
  the Joos quote). Wernli & Davies 1997 QJRMS 123 (NOT READ).
- Arithmetic (DERIVED): 600 hPa / 48 h = 0.35 Pa/s; at 600 hPa (ρ ≈ 0.75) w ≈ 4.7 cm/s — the criterion's MINIMUM mean ascent.
- **Field & Wood 2007**, J. Climate 20, 233–254, doi:10.1175/JCLI3998.1 (READ §3, §8, Table 1) and **its corrigendum**, J.
  Climate 20, 5208, doi:10.1175/JCLI4396.1 (READ): the composite rain rates "increased quantitatively by ∼40% on average", the
  WCB constant **c = 0.023 [originally 0.016]**; corrected cyclone-mean rain **1.99–5.38 mm/day** across the nine strength ×
  moisture classes (the prior note's 1.66–3.24 are the uncorrected values — superseded).

### 1.2 Laws for the ascent's speed
- **Thermal wind** (Biddiscombe, Ambaum & Harvey 2026, EGUsphere doi:10.5194/egusphere-2026-3043, READ §2): eq. 5
  `f ∂u/∂z = −(g/T)(∂T/∂y)_p = −(g/c_p)(∂s/∂y)_p`. LAW, body constants g, c_p explicit.
- **Eady growth rate** (same, READ): eq. 1 "The Eady growth rate is usually defined as σ_u ≈ 0.31 |f|/N ∂u/∂z", "generally
  considered a good measure of observed eddy growth rate" (citing Eady 1949; Lindzen & Farrell 1980, JAS 37, 1648–1654 — NOT
  READ; the 0.31 is the Eady model's maximum growth, a theory constant, not an Earth fit). With eq. 5 (DERIVED):
  **`σ_E = 0.31 g |∂T/∂y| / (T N)`** — f cancels, so it stays finite toward the Hadley edge (QG validity still needs Ro ≪ 1).
- **QG omega equation** (UW ATMS 441 notes ch. 6, Holton-based, READ §6.4): `(σ∇² + f₀²∂²/∂p²) ω = f₀ ∂/∂p[V_g·∇(ζ_g + f)] +
  ∇²[V_g·∇(−∂Φ/∂p)] − (κ/p)∇²J`; "the advection on the right is accomplished by the thermal wind". Scale (DERIVED): with
  ∇θ from thermal wind, the forcing ~ f U U_z / L², the operator ~ N² w / L², so **`w ~ f U U_z / N² = U·s`**, `s = f U_z/N²`
  the isentropic slope; with `U = U_z H` and `L_d = N H / f`: `w ~ U² / (N L_d)` = Holton's `Ro·U·H/L` at L = L_d. O(1)
  coefficient NOT given by the scaling. Ratio to the Eady form (DERIVED): `σ_E H / (s U) = 0.31 Ri^{1/2}` (Ri = N²/U_z²) —
  1.5 on Earth (Ri ≈ 25); the two diverge on a body whose Ri differs much: a bench must decide.
- **Moist narrowing of ascent.** Zurita-Gotor 2005, JAS 62, 4450–4458 (JAS3630; READ §2–3): reduced static stability rS in
  saturated ascent; "in each region the local wavenumber scales as the dry/moist Rossby radius, so that the ratio between the
  updraft and downdraft widths is given by the simple analytical expression L_u/L_d = r^{1/2}"; EFT's moist growth "amplification
  of roughly 2.5" at vanishing moist stability. O'Gorman, Merlis & Singh 2018, QJRMS 144, 208–217, doi:10.1002/qj.3195 (READ §1,
  §2, §5): "Mass continuity implies that the ratio of updraught to downdraught vertical velocities should also scale as r^{−1/2}";
  r = (Γ_m/Γ_d)(∂θ*_e/∂p)/(∂θ/∂p) (their footnote, from Fantini 1995 eq. 7, NOT READ); O'Gorman 2011 (JAS 68, 75–90,
  doi:10.1175/2010JAS3537.1; SECOND-HAND): "λ = 1 − a_u, where a_u is the updraught area fraction given by L_u/(L_u + L_d)", so
  **`a_u = r^{1/2}/(1 + r^{1/2})`**. BUT, READ: in fully nonlinear (macroturbulent) runs the skewness of ω is only 1.3–2.2 and
  λ 0.65–0.72 (a_u 0.28–0.35) over T_g 270–316 K, and λ "remains roughly constant at a value slightly greater than 0.7 for
  r < 0.2"; "nonlinear equilibration to a macroturbulent state can greatly reduce the skewness" — the unstable-mode r^{1/2} law
  overstates narrowing at small r. These are idealized-GCM readings (Earth-like aquaplanet), not laws for a_u.
- Not reached: Pendergrass & Gerber 2016 (J. Climate 29, 6445; NOT READ) — a stochastic model of the ω distribution that would
  give a raining share from a PDF; Booth et al. 2015 moist life cycles (NOT READ); Emanuel, Fantini & Thorpe 1987 (NOT READ).

### 1.3 The raining share σ — condensation balance (prior note §2.1: O'Gorman & Schneider 2009 READ; Fulks 1935 NOT READ)
- `P = σ · ε · M_r · Δq`, `M_r = ρ̄ w_r` (the raining air's mass flux, constant along the slab), `Δq = q_s(z_b) − q_s,ma(z_t)`.
  So **`σ = P / (ε ρ̄ w_r Δq)`** (DERIVED rearrangement); ε = 1 as Field & Wood's WCB model states: "It is assumed that all of
  the moisture transported along and up the WCB is rained out" (READ).
- **Field & Wood's WCB law** (READ §3): `M_wcb ≈ ρ₀ q₀ V_bl h_bl w_wcb`, `R_wcb ≈ ρ₀ q₀ V_bl h_bl w_wcb / A_c`, with ρ₀q₀ =
  k⟨WVP⟩/S, h_bl ≈ S, "letting c = w_wcb k / A_c gives R_wcb = c⟨WVP⟩⟨V⟩"; V_bl the surface wind. EARTH FIT: c = 0.023 (mm/day,
  SI; corrigendum) over a 2000-km circle; the belt width w_wcb is what c fits ("the implied width of the warm conveyor belt may
  seem large compared to case study analyses"). It predicts P, which the cell already has; usable as a check, not as w_r.
- Where `σ > a_u` (or > 1) the transient ascent cannot make the cell's rain: state it (convective, orographic or advected rain),
  never patch it. Where |∂T/∂y| → 0 and it rains, σ_E → 0 and the chain has no answer: same statement.

| Piece | Kind | Constants |
|---|---|---|
| thermal wind, `σ_E = 0.31 g|∂T/∂y|/(T N)` | LAW (theory) | 0.31 Eady/Lindzen–Farrell; g, T, N from the body |
| `w ~ f U U_z/N²` | LAW as a scale | O(1) unstated |
| `L_u/L_d = r^{1/2}`, `w_u/w_d = r^{-1/2}` | LAW (unstable modes) | r from the profile; overstated at small r (GCM) |
| a_u 0.28–0.35, skewness 1.3–2.2 | idealized-GCM reading | — |
| WCB ≥ 600 hPa/48 h, 5–7 % frequency, > 60 % of DJF rain | EARTH readings / definition | — |
| `R = c⟨WVP⟩⟨V⟩` | EARTH FIT | c = 0.023, Earth's oceanic cyclones 2003–2005 |
| `w_r = σ_E (z_t − z_b)` | DERIVED hypothesis | none new |

## 2. The rain-out length λ = w·τ_p

### 2.1 Autoconversion — too slow to matter in frontal layers
- KK2000 (Khairoutdinov & Kogan 2000, MWR 128, 229–243; NOT READ) as tabulated by **Wood 2005b** ("Drizzle in stratiform
  boundary layer clouds. Part II", JAS 62, 3034–3050; READ Table 1 and abstract): autoconversion `A q_L^{2.47} N_d^{−1.79}
  ρ^{−1.47}` (A = 7.42×10¹³; kg m⁻³ s⁻¹, q_L kg m⁻³, N_d m⁻³) ≡ the usual `1350 q_c^{2.47} N_c^{−1.79}` (kg/kg, cm⁻³) — checked
  equal (DERIVED unit conversion); accretion `67 (q_L q_D)^{1.15} ρ^{−1.3}`; Kessler `10⁻³ max(q_L − 5×10⁻⁴, 0)` and accretion
  `0.29 q_L q_D^{7/8} N_D^{1/8}`. All EARTH FITS (KK: LES of marine Sc with bin microphysics). Wood (READ): "Autoconversion,
  although necessary for the production of drizzle drops, is much less important than accretion throughout the lower 80% of the
  cloud layer"; schemes' autoconversion "seriously disagree in some cases".
- Numbers (DERIVED, KK at q_c 1.56–3.56×10⁻⁴ kg/kg = Korolev's 0.14–0.32 g/m³ at ρ 0.9): τ_auto = 4.4 / 1.3 days at N 55 cm⁻³
  (sea), 63 / 19 days at 244 cm⁻³ (land). A layer with nothing falling into it keeps its water (λ ≫ depth → adiabatic) — Korolev's
  thin quasi-adiabatic layers (55 % < 500 m) and Albrecht's non-drizzling Sc agree (prior note §1.1).

### 2.2 Accretion by precipitation from above (the seeder–feeder) — the law that sets λ
- **Collection kernel** (Krueger, Utah ATMOS 5200 notes; READ): "P(R,r)dr = π(R + r)²[u(R) − u(r)]E(R,r)n(r)dr where
  π(R + r)²[u(R) − u(r)] is the volume swept out by the larger droplet per unit time, E(R,r) is the collection efficiency".
- DERIVED (r ≪ R, u(r) ≪ u(R), E constant over the collectors): cloud water decays at `k = (π/4)E∫D²V N dD`; the precipitation
  mass flux is `P_loc = ρ_w(π/6)∫D³V N dD`; so `k = 3 E P_loc / (2 ρ_w D_eff)`, `D_eff = ∫D³VN / ∫D²VN`:
  **`τ_acc = 2 ρ_w D_eff / (3 E P_loc)`** — the fall-speed law enters only through the weighting of D_eff (g-dependent only there).
  For Marshall–Palmer `N₀e^{−ΛD}`, Λ = 4.1 R^{−0.21} mm⁻¹ (R mm/h; SECOND-HAND via a search snippet of UAH notes; Marshall &
  Palmer 1948 NOT READ; EARTH FIT, Ottawa rain) and V ∝ D^{0.67} (NOT READ): `D_eff = 3.67/Λ = 0.895 R^{0.21}` mm (DERIVED).
- Numbers: at 1 mm/h, E 0.8: τ_acc = 2 685 s (45 min). Cross-check: KK accretion with q_r = P/(ρV) = 7.7×10⁻⁵ (V 4 m/s, ρ 0.9)
  and q_c 1.56×10⁻⁴: τ = 2 980 s. Two independent routes agree within 11 %.
- E (collision efficiency of ~10 µm droplets on mm drops, ~0.6–1) is a physical function of the droplets' Stokes number, which
  holds g, μ and ρ_a — tabulated by laboratory and theory (Beard & Grover-type; NOT READ): the body-generic road, owed.
- **With the condensation balance, w_r cancels** (DERIVED): `P_loc = ε ρ_a w_r Δq` ⇒ `λ = w_r τ_acc =`
  **`2 ρ_w D_eff / (3 E ε ρ_a Δq)`**. Numbers: warm-sector column (D_eff 0.90 mm, ρ_a 1.13, Δq 7.0 g/kg) **95 m** (E = 1: 76 m);
  winter column (Δq 3.4 g/kg, ρ_a 1.09) **201 m** (E = 1: 161 m). Korolev 2007: λ ≈ 117 m (his 0.14 g/m³ ÷ β_ad 1.2×10⁻³),
  cell depth 250–500 m (prior note, READ). Agreement within ×2 with no constant fitted.
- Snow as the seeder (Korolev's layers are supercooled, 0 to −35 °C): an aggregate sweeps more area per mass than a drop but rimes
  ~10 µm droplets with lower efficiency; the same formula holds with `ρ_w D_eff → (3/2)·(m/A)` of the snow (DERIVED); the snow's
  mass–area and riming efficiencies were NOT READ in this pass.

### 2.3 Ice: the WBF glaciation (Korolev, McFarquhar, Field et al. 2017, "Mixed-phase clouds: progress and challenges",
Meteor. Monogr. 58, ch. 5, doi:10.1175/AMSMONOGRAPHS-D-17-0001.1; READ §3a–c)
- Glaciation time at u_z = 0 (eq. 5-5, from Korolev & Mazin 2003, JAS 60, NOT READ): `τ_gl ∝ [((q_w0 + q_i0)/N_i)^{2/3} −
  (q_i0/N_i)^{2/3}] / (4π c A_i S_i)` (prefactor with ρ_i/ρ_a to the 1/3; garbled in extraction, structure certain); "the
  glaciation time may vary from hundreds of seconds to hours".
- Liquid survives in ascent faster than (eq. 5-8) **`u_z* = ((e_ws − e_is)/e_is) η N_i r̄_i`** ("if u_z > u_z*, … both ice particles
  and liquid droplets grow").
- Both need N_i (and r̄_i). No body-generic law for ice nucleation was found; Earth's INP spectra are aerosol fits (DeMott et al.
  2010, NOT READ). The liquid layer's depth (Korolev's median 470 m, mean 660 m, thinner when colder) therefore has NO lawful
  source in the cell's inputs today — a MARKED gap. Order check only (DERIVED): at w_r 5 cm/s a liquid layer of 470 m means a
  glaciation time ≈ 2.6 h, inside Korolev's "hundreds of seconds to hours".
- Combined (DERIVED): `1/τ_p = 1/τ_acc + 1/τ_auto (+ 1/τ_gl)`; in a raining column τ_acc dominates by 1–3 orders.

## 3. Depth and top of the rain-made layer
- **Base:** the LCL (Romps 2017, in the model). WMO: Ns "base … situated at the level where the snow melts into rain"; CloudSat
  2B-CLDCLASS: Ns base 0–4 km, "thick", "prolonged rain or snow" (prior note, READ).
- **Top, option A (recommended): the slantwise ascent's end** — the inflow air's moist adiabat to its level of neutral buoyancy
  against the free-troposphere profile. Physical basis READ only as Earth readings (WCB air from the warm-sector boundary layer
  "to the upper troposphere", "close to the tropopause"); Emanuel 1988 slantwise neutrality (NOT READ). The inflow air: the cell's
  own surface air is the poleward side of a cyclone, the WCB air comes from the warm sector equatorward (Field & Wood's k: "the
  equatorward side of the cyclone is more moist than the mean"). Which air to lift is a stated choice (DERIVED proposal: the warmest
  surface θ_e within one local deformation radius equatorward), not a published rule.
- **Top, option B: the condensation balance** `q_s,ma(z_t) = q_s(z_b) − P/(σ ε ρ̄ w_r)` — lawful only if σ comes from elsewhere
  (e.g. a_u); with σ from P (§1.3) it is circular. B with σ = a_u and w_r from §1.2 overdetermines P: the mismatch is a test.
- **Checks:** WCB ascent ≥ 600 hPa from below ~800 hPa (Joos/Madonna) → system depth ≳ 6–8 km; Field & Wood cyclone-mean IR top
  258–267 K (all clouds; READ). No measured Ns geometric-thickness climatology was reached (CloudSat per-type statistics not found
  in open text; Sassen & Wang 2008 GRL 35, L04805 NOT READ) — owed if a number is needed.
- **Korolev's liquid depths are not the system depth**: the column is Ns (liquid low) under As/ice; the liquid share is §2.3's gap.

## 4. Horizontal structure
- With λ independent of w_r (§2.2), the water plateau `β_ad λ` does not vary with the ascent's strength: inside the raining
  share the deck's water is horizontally uniform and **LWP ∝ depth** (Korolev's LWP ≈ 0.14 ΔZ), so `FSD_LWP = σ_depth/depth`
  (DERIVED). Wood (prior note, READ): stratus "do not generate their own mesoscale variability, but may exhibit such variability if
  it is imposed by the large scale flow". The main structure is the share's EDGE (σ), placed by the cyclones (the storm list's
  Field & Wood composites, B149), not a sub-cell FSD.
- Published spreads (prior note): ice FSD by Hill et al. 2011 (READ there) for the As/ice part; Barker 1996 Sc ν (SECOND-HAND).
  No published FSD of LWP for nimbostratus/frontal layers was found.
- The ascent itself is skewed (ω skewness 1.3–2.2, O'Gorman 2018) — the share and its edges, not the water, carry it.

## 5. Ranking (1 = published, generic for any body, only what the cell has)

1. **The Eady-time slab** (§1.2–1.3, §2.2, §3A). Published: thermal wind, σ_E with 0.31, the condensation balance, the collection
   kernel, the moist adiabat. DERIVED: `w_r = σ_E D`, the λ in which w_r cancels. Earth fits: D_eff (Marshall–Palmer, weak R^{0.21}),
   E (physical, tables owed), ε = 1 (stated). Needs one input the brief does not list: **|∂T/∂y| from the climate's own cells**
   (shard-side, no crossing). Gaps: which air is lifted (§3A), the liquid/ice split (§2.3), the identification's validity off
   Earth (bench vs option 2, which differs by 0.31 Ri^{1/2}).
2. **The moist QG scale**: `w_r ~ (U_T²/(N L_d))·r^{-1/2}`, `U_T = H g|∂T/∂y|/(f T)`, rest as (1). Published pieces, but an O(1)
   scale with no coefficient — the coefficient would become a knob. Earth: 3.3 cm/s dry, 6.6 cm/s at r = 0.25.
3. **Field & Wood's WCB flux** (c = 0.023 Earth fit): explains P, gives neither w_r nor σ without the fitted belt width.
4. **σ = a_u** (0.28–0.35): 2–5× Earth's WCB frequency; keep only as the bound σ ≤ a_u.

**The chain of option 1** (every body constant explicit: g, c_p, R_d, R_v, L, ρ_w, Ω):
1. `z_b` = LCL of the cell's surface air; `T_b, q_b = q_s(T_b, p_b)`.
2. `z_t` = LNB of the lifted inflow air's moist adiabat against the free-troposphere profile (§3A); `Δq = q_b − q_s,ma(z_t)`.
3. `N² = (g/θ)∂θ/∂z` of the free troposphere (beyond the Hadley edge: its lapse-rate profile); `σ_E = 0.31 g|∂T/∂y| / (T N)`.
4. `w_r = σ_E (z_t − z_b)`; `ρ̄` the column's mean density; `M_r = ρ̄ w_r`.
5. `σ = P / (ε M_r Δq)`, ε = 1; refuse (state) where σ > a_u = r^{1/2}/(1 + r^{1/2}) or ∂T/∂y ≈ 0.
6. `P_loc = P/σ`; `D_eff = 0.895 (P_loc in mm/h)^{0.21}` mm (MARKED Earth fit); `λ = 2 ρ_w D_eff / (3 E ε ρ_a Δq)`, E MARKED
   until the Stokes-number law is read; add `τ_auto` (KK, MARKED) in parallel where nothing falls (σ-free thin layers).
7. Water: `LWC(z') = β_ad(z) λ (1 − e^{−z'/λ})`, `β_ad = ρ_a (c_p/L)(g/c_p − Γ_m)`; `f_ad = 2(λ/D)[1 − (λ/D)(1 − e^{−D/λ})]`.
   Liquid vs ice above: MARKED gap (§2.3).

**Earth check** (45°, f 1.03×10⁻⁴; |∂T/∂y| 6×10⁻⁶ K/m, T̄ 260 K → U_z 2.2×10⁻³ s⁻¹; N 0.011 s⁻¹; warm-sector inflow 285 K,
RH 0.85 → base ~300 m, q_b 7.1 g/kg; top ~350 hPa, depth 7.7 km, Δq 7.0 g/kg; ρ̄ 0.85):
σ_E 6.4×10⁻⁶ s⁻¹ (0.55/day, e-folding 1.8 d) | w_r 4.9 cm/s (WCB ≥ ~4.7) | M_r 0.042 kg m⁻² s⁻¹ | P_loc 1.05 mm/h |
σ 0.08 / 0.16 / 0.21 at P 2.0 / 4.0 / 5.4 mm/day (WCB 5–7 % frequency carrying > 60 % of the rain ⇒ 0.05–0.13) |
a_u 0.33 at r 0.25 (bound holds) | λ 95 m (this column), 201 m (Korolev-like winter column) vs 117 m measured |
LWC plateau 0.19–0.4 g/m³ vs 0.14 (deep mean) and 0.32 (layer-max mean) | QG-scale cross-check 3.3 (dry) – 6.6 (moist) cm/s.

## References
- Biddiscombe, R., M. Ambaum, B. Harvey, 2026: A new simple and accurate measure of baroclinicity. EGUsphere preprint,
  doi:10.5194/egusphere-2026-3043 (READ §2, eqs. 1–5).
- Field, P. R., R. Wood, 2007: J. Climate 20, 233–254, doi:10.1175/JCLI3998.1 (READ §3, §8, Table 1); Corrigendum, J. Climate 20,
  5208, doi:10.1175/JCLI4396.1 (READ).
- Joos, H., M. Sprenger, H. Binder, U. Beyerle, H. Wernli, 2023: Warm conveyor belts in present-day and future climate
  simulations. Part I. Weather Clim. Dynam. 4, 133–155, doi:10.5194/wcd-4-133-2023 (READ discussion version wcd-2022-38 v4).
- Korolev, A., G. McFarquhar, P. Field, et al., 2017: Mixed-phase clouds: progress and challenges. Meteor. Monogr. 58, ch. 5,
  doi:10.1175/AMSMONOGRAPHS-D-17-0001.1 (READ §3a–c, eqs. 5-2, 5-5, 5-8).
- Krueger, S., Univ. of Utah ATMOS 5200 "Collision-coalescence" notes (READ; teaching material).
- O'Gorman, P. A., T. M. Merlis, M. S. Singh, 2018: QJRMS 144, 208–217, doi:10.1002/qj.3195 (READ §1–3, §5–6).
- UW ATMS 441 (2010) ch. 6 "Synoptic scale motions I: QG analysis" notes (READ §6.2, §6.4; teaching material after Holton).
- Wood, R., 2005b: Drizzle in stratiform boundary layer clouds. Part II: Microphysical aspects. JAS 62, 3034–3050 (READ abstract,
  §1, Table 1; DOI not checked).
- Zurita-Gotor, P., 2005: Updraft/downdraft constraints for moist baroclinic modes and their implications for the short-wave
  cutoff and maximum growth rate. JAS 62, 4450–4458, doi:10.1175/JAS3630.1 (READ §1–3).
- ABSTRACT: Madonna, E., H. Wernli, H. Joos, O. Martius, 2014: J. Climate 27, 3–26, doi:10.1175/JCLI-D-12-00720.1.
- SECOND-HAND: Pfahl et al. 2014 (J. Climate 27, Part II; via Joos 2023); O'Gorman 2011 (JAS 68, 75–90, doi:10.1175/2010JAS3537.1;
  via O'Gorman 2018); Fantini 1995 (via O'Gorman 2018); Khairoutdinov & Kogan 2000 (MWR 128, 229–243) and Kessler 1969 (via Wood
  2005b); Marshall & Palmer 1948 Λ = 4.1R^{−0.21} (via a search snippet).
- NOT READ: Lindzen & Farrell 1980 (JAS 37, 1648–1654); Eady 1949; Emanuel, Fantini & Thorpe 1987; Emanuel 1988; Wernli & Davies
  1997; Pendergrass & Gerber 2016 (J. Climate 29, 6445); Booth et al. 2015; Korolev & Mazin 2003 (JAS 60, 2957); Korolev & Isaac
  2003 (QJRMS 129); Sassen & Wang 2008 (GRL 35, L04805); Ellis et al. 2009 (GRL 36, L03815); DeMott et al. 2010; Seifert & Beheng
  2001; Liu & Daum 2004; Beard & Grover 1974; Locatelli & Hobbs 1974; Atlas & Ulbrich 1977; Holton & Hakim 2013.
