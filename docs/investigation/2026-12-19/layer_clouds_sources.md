# Layer clouds by large-scale ascent: their water, depth and spread (sources, 2026-12-21)

The question: the cell-seasons with almost no surface buoyancy flux (F ≈ 0: cold or far seas, winter land) rain by Slingo's
cover but have no thermals, so today's entraining parcel keeps < 1 % of its water and nothing is drawn. The owner's sketch:
LAYER clouds by synoptic/frontal ascent, "their water near the adiabatic, their depth from the climate's own saturated
column". Read-only research; no repository file changed. **READ** = the full text (or the stated part) was read in this pass;
**ABSTRACT** = only the abstract; **SECOND-HAND** = quoted by another source; **DERIVED** = this note's own algebra or
arithmetic, not a published result.

## 0. Bottom line

1. **"Near the adiabatic" holds only for THIN layers.** Every measurement found agrees: a non-precipitating layer a few
   hundred metres deep is close to adiabatic; a deep, precipitating layer is far below it. The largest dataset (Korolev et al.
   2007: 584 LWC profiles in midlatitude frontal St/Sc/Ns/As/Ac) finds a quasi-linear (quasi-adiabatic) profile in a layer's
   lowest ~500 m, then a CONSTANT LWC ≈ 0.14 g m⁻³ above, so **LWP ≈ 0.14·ΔZ** (linear, not ∝ ΔZ²), and near the tops of
   layers deeper than 2 km the water is **5–10 times below adiabatic**. The sketch should be corrected to "adiabatic near the
   base, rained out above."
2. **The published law that ties a layer cloud's depth to the cell's inputs is the condensation balance** (Fulks 1935;
   O'Gorman & Schneider 2009 eq. 1, READ): precipitation = the column condensation of saturated air rising along the moist
   adiabat, `P ≈ ε ∫ ρ w (−∂q_s/∂z)|_ma dz`, with `−∂q_s/∂z|_ma = (c_p/L)(g/c_p − Γ_m)` (every body constant explicit). With a
   constant mass flux `M = ρw` it closes as `q_s,ma(z_t) = q_s(z_b) − P/(εM)` (the textbook form, SECOND-HAND via Krueger's
   course notes). The cell has P (Slingo inverted) and the base (LCL); its only ascent is the season-mean surface convergence
   (continuity: `w(h) = −∫₀ʰ D dz`), which is the law's weak input (§2.1).
3. **"Depth from the saturated column" has no published law behind it** with what the cell holds: the column saturation r
   carries no vertical structure, and raining midlatitude cyclones on Earth average r ≈ 0.58–0.62 (Field & Wood 2007, READ) —
   below any critical RH (Slingo/Sundqvist ~0.8) if spread uniformly, so r alone cannot place a saturated layer (§2.3).
4. **Ranked law (§5):** (1) the condensation balance for the depth + a lifted slab with first-order rain-out for the water
   profile (its shape reproduces Korolev's measured profiles; its one length `λ = w·τ_p` has no generic law — Korolev's data
   give λ ≈ 120 m, an Earth reading, MARKED); (2) Sundqvist/Slingo RH_c with an assumed RH profile; (3) the sketch as stated.

## 1. The water of stratiform layer clouds

### 1.1 Measurements

| Source | Status | Clouds | Adiabatic fraction / LWC |
|---|---|---|---|
| **Korolev, Isaac, Strapp, Cober & Barker 2007**, QJRMS 133, 1693–1699, doi:10.1002/qj.147 | READ | 584 supercooled liquid layers, 67 flights, 5 campaigns (Newfoundland, S. Ontario/Quebec, winter), "mainly in midlatitude supercooled stratiform frontal clouds" (St, Sc, Ns, As, Ac); cases with precipitation below base EXCLUDED; 0 to −35 °C; surface to 7 km | ΔZ < 500 m (55 % of layers): LWC quasi-linear with height, max near 0.8 ΔZ. ΔZ > 500 m: quasi-linear in the lowest ~500 m, then ~constant; mean LWC **0.14 g m⁻³ independent of ΔZ**; **LWP ≅ 0.14 ΔZ** (eq. 1; g m⁻², m) "different from the adiabatic prediction in which LWP is proportional to ΔZ²". Tops of ΔZ > 2 km layers **5–10× below adiabatic**. Max LWC per layer: mean 0.32, median 0.31, max 1.0 g m⁻³ (100 m averaging). |
| Korolev 2007, the cause (§5) | READ | — | "the vertical transport of cloud parcels in deep stratiform clouds is limited … cloud parcels may not travel from cloud base to cloud top … but rather oscillate around certain levels", closed cells by gravity waves or shear; each cell quasi-adiabatic; cell depth `ΔH_c = W_max/β_ad` (eq. 2) ≈ 250 m (W_max 0.3 g m⁻³, β_ad 1.2×10⁻³ g m⁻³ m⁻¹ at −5 °C, 700 hPa), "perhaps more consistent with … ΔZ ~ 500 m". |
| **Lewis 1947**, NACA TN 1391 "Icing properties of noncyclonic winter stratus clouds" | READ (scanned text) | winter stratus "in the absence of significant cyclonic or frontal" activity, formed by turbulent mixing (constant specific humidity, adiabatic lapse) | where no snow fell the measured LWC was "in good agreement" with the adiabatic graph; **snowfall depletes** the liquid, especially in the lower cloud; the layer's thickness is bounded by the surface turbulence layer. |
| **Kline & Walker 1951**, NACA TN 2306 "Meteorological analysis of icing conditions encountered in low-altitude stratiform clouds" | ABSTRACT | 22 + 74 winter flights round cyclones | layer-mean LWC "seldom exceeded two-thirds of that which could be released by adiabatic lifting"; local areas near tops reached adiabatic; supercooled water least likely in the SE/NE quadrants "where precipitation typically results from converging air and lifting over warm fronts". |
| **Albrecht, Fairall, Thomson, White, Snider & Schubert 1990**, GRL 17, 89–92 | READ | marine Sc, San Nicolas Island, FIRE July 1987 (ceilometer + sodar + radiometer) | LWP close to adiabatic most of 3 days; one 4-h period ~50 % (drizzle); hourly envelope follows adiabatic for depths to 400 m; "clouds greater than 300 m in depth in which the water content was clearly less than adiabatic". Quotes aircraft Sc: near adiabatic at base to 0.3 near top (Albrecht 1985; Nicholls & Turton 1986). |
| **Wood 2005**, JAS 62, 3011–3033 "Drizzle in stratiform boundary layer clouds. Part I" | READ (§2, §5) | 12 UK-aircraft BL stratiform cases | `f_ad = LWP/LWP_ad`, LWP_ad = ½Γ_ad(z_i − z_CB)²; cases from ≈1 to strongly subadiabatic; **balance law (eq. 5–6): `d(LWP)/dt = (LWP_ad − LWP)/τ_rep − LWP/τ_driz`, `f_ad = (1 + τ_rep/τ_driz)⁻¹`**, τ_driz = LWP/R_CB (1.8–160 h); f_ad ~0.5 for τ_driz = (0.1–0.5)τ_w; Nicholls & Leighton 1986's f_ad ≈ 0.8 for entrainment alone (SECOND-HAND). |
| **Merk, Deneke, Pospichal & Seifert 2016**, ACP 16, 933–952, doi:10.5194/acp-16-933-2016 | READ (§2–4.1) | single-layer, all-liquid, NON-drizzling continental clouds, Leipzig 2012–13 (radar + ceilometer + MWR) | mean f_ad **0.63 ± 0.22**, IQR 0.46–0.81; thicker clouds less adiabatic; thin (H < 400 m) give f > 1 (measurement); slightly more adiabatic in updrafts (median 0.78 vs 0.61 in one case). Quotes Boers et al. 2006 "a range of [0.3, 0.9] is seen as common", typical 0.6. |
| Kim et al. 2008, JGR doi:10.1029/2007JD008961 | SECOND-HAND (Braun et al.) | SGP continental stratus | the adiabatic regime defined 0.8 < α < 1.2; many clouds 0.1–0.8. |

### 1.2 Theory: why thin layers are adiabatic and deep ones are not

- A layer lifted as a whole entrains no dry environment through its sides (the "environment" is the cloud itself); what is left
  to deplete it is **precipitation fallout** and mixing across its top (Korolev 2007 §4.1 lists "entrainment of drier air,
  mixing, precipitation fallout and radiative heating/cooling"; Lewis 1947: snow). Ice aloft makes it worse (Wegener–Bergeron–
  Findeisen; not researched here).
- Wood 2005's balance is the published law form: water relaxes to adiabatic on the replenishment time and is lost on the
  rain-out time. For a **steadily lifted slab** the same idea in height is (DERIVED, first-order removal on time τ_p, plug flow
  at w, adiabatic gradient β_ad in g m⁻³ m⁻¹):
  `w·dLWC/dz = w·β_ad − LWC/τ_p` ⇒ **`LWC(z') = β_ad·λ·(1 − e^{−z'/λ})`, `λ = w·τ_p`** (z' above base) —
  linear (adiabatic) over the lowest ~λ, then constant at β_ad·λ: **exactly Korolev's measured shape**. Its adiabatic fraction
  over a layer of depth D: **`f = 2(λ/D)[1 − (λ/D)(1 − e^{−D/λ})]`** → 1 for D ≪ λ, → 2λ/D for D ≫ λ (Korolev's 1/ΔZ).
  Numbers (this note): D/λ = 0.5 → 0.85; 1 → 0.74; 2 → 0.57; 5 → 0.32; 10 → 0.18; 20 → 0.095. Korolev's deep-layer
  mean (0.14 g m⁻³ ÷ β_ad 1.2×10⁻³) gives **λ ≈ 117 m**, and with it f(1 km) 0.23 and f(3 km) 0.08 match his eq. 1 (0.23, 0.078).
  Also τ_p = LWP/R is Wood's τ_driz, so the rain closes the loop (R = condensation − outflow at the top).
- **What has no generic law:** λ (or τ_p). A rain-out time needs microphysics (e.g. Kessler 1969's k₁ = 10⁻³ s⁻¹ and 0.5 g kg⁻¹
  threshold, an Earth calibration; NOT read). Korolev's λ ≈ 120 m (or his ΔH_c 250–500 m) is an Earth reading, winter,
  supercooled, southern Canada — it would be MARKED.

## 2. The depth, top and base

### 2.1 The condensation balance (Fulks 1935; O'Gorman & Schneider 2009) — the law

- **O'Gorman & Schneider 2009**, PNAS 106, 14773–14777, doi:10.1073/pnas.0907610106 (READ): "The condensation rate needed to
  maintain the water vapor content of the rising air near saturation is given by `c = −ω dq_s/dp|θ*`" (eq. 1), the derivative
  along a moist adiabat; equivalently `c ≈ ω c_p T/(Lθ) dθ/dp|θ*`: "the latent heat release in condensation balances … the
  adiabatic cooling in updrafts". Eq. 2: `P_e ~ −{ω_e dq_s/dp|θ*,T_e}`, a mass-weighted tropospheric integral, "a large-scale
  average over precipitation systems … the net precipitation rate P_e appears on the left-hand side rather than a column-
  integrated condensation rate"; it captures the extratropical extremes' changes in the CMIP3 median (thermodynamic part fits
  the extratropics, not the tropics). No efficiency factor is stated in the paper.
- **Fulks 1935**, "Rate of precipitation from adiabatically ascending air", Mon. Wea. Rev. 63 (NOT read; listed in MWR's index;
  Kuhn 1953: "Fulks' expression assumes that the air is saturated throughout the period in which it is being lifted"). Bannon
  1948, QJRMS 74, "The estimation of large-scale vertical currents from the rate of rainfall" inverts it (title only).
- In height and with every body constant explicit (DERIVED from moist static energy, `c_p dT + g dz + L dq_s = 0`):
  `−∂q_s/∂z|_ma = (c_p/L)(g/c_p − Γ_m)`. With constant mass flux M = ρw from base to top and complete rain-out:
  **`P = ε·M·[q_s(z_b) − q_s,ma(z_t)]`** (Krueger, Univ. Utah ATMOS 5310 notes, READ: "cloud-base precipitation rate =
  vertically integrated condensation rate", `P = [w_s(T_b,p_b) − w_s(T_t,p_t)]·M`; their classroom Ns example: base 950 hPa,
  top 300 hPa, M 0.1 kg m⁻² s⁻¹ — an exercise, not data). Solved for the top: **`q_s,ma(z_t) = q_s(z_b) − P/(ε·M)`**, z_t found
  along the undilute moist adiabat (the model's undiluted twin already walks it).
- Sizes (this note, Bolton's e_s): along the moist adiabat −dq_s/dz ≈ 1.9 g kg⁻¹ km⁻¹ at 285 K/950 hPa, 1.7 at 280/900,
  1.5 at 273/800, 1.2 at 265/700; β_ad 2.2, 2.0, 1.5, 1.1 ×10⁻³ g m⁻³ m⁻¹.
- **ε (precipitation efficiency):** Field & Wood 2007's WCB model assumes "all of the moisture transported along and up the WCB
  is rained out" (ε = 1; Harrold 1973, Carlson 1998, SECOND-HAND). No published ε for stratiform layers was found.
- **The ascent M — the cell's weak input.** The cell has the season-mean surface divergence D_s; continuity gives
  `w(h) = −∫₀ʰ D dz` (≈ −D_s·h for a convergent layer h deep; which h — the sub-cloud layer to the LCL, or the friction layer —
  is a choice the law does not make). Capacity (this note, 280 K, 970 hPa): D_s = −3×10⁻⁶ s⁻¹ over 1 km lifts at 3 mm s⁻¹ and
  can rain at most **2.0 mm day⁻¹** even if all vapour condenses; over 300 m, 0.6 mm day⁻¹. Earth's cyclone-mean rain is
  1.7–3.2 mm day⁻¹ (Field & Wood 2007 Table 1). So in storm tracks the mean convergence will often fall short: the season's
  rain there is made by TRANSIENT ascent (fronts, the WCB at tens of cm s⁻¹) that a season mean averages away. When
  `P ≥ ε M q_s(z_b)` the law has no finite top (the whole condensing column); where D_s ≥ 0 (sinking) yet it rains it has no
  solution at all. These must be stated, not patched.

### 2.2 Base

The LCL of the surface air (Romps 2017, already in the model). Readings: WMO — Ns "generally has no clear undersurface … This
'base' is situated at the level where the snow melts into rain" and "usually having a lower base than Altostratus"; low ragged
clouds frequently under it (cloudatlas.wmo.int, READ). CloudSat 2B-CLDCLASS Table 3 (READ, midlatitude composite of WMO 1956,
Parker 1988, Uddstrom & Gray 1996, Moran et al. 1997): **Ns base 0–4 km, "prolonged rain or snow", horizontal 50–1000 km,
vertical "thick"; St base 0–2 km, "none or slight" rain, 10² km, "homogeneous", vertical "shallow"; As base 2–7 km, no rain,
10³ km homogeneous, "moderate", LWP ~ 0 (ice).**

### 2.3 Depth from the column saturation r — no law found

- The cell's r is Bretherton, Peters & Back 2004's column relative humidity (WVP/WVP_sat; Field & Wood 2007 use the same,
  READ). It has no vertical structure: in the model's own free troposphere the vapour decays on the same scale height as
  saturation, so RH is uniform with height and no layer is singled out.
- RH_c laws (Slingo 1987 layer clouds `C = ((RH − RH_c)/(1 − RH_c))²`, RH_c ≈ 0.8; Sundqvist et al. 1989 `C = 1 −
  √((1 − RH)/(1 − RH_c))`; both NOT read in this pass, standard forms) act per LEVEL and need the level's RH. Earth's raining
  cyclones average **RH_col 0.58–0.62** (Field & Wood 2007 Table 1, nine strength × moisture classes) — below RH_c if uniform.
  A depth from r would need an assumed RH profile (e.g. Manabe & Wetherald 1967's; not read): that is the profile choosing the
  depth, not r. Refused as the depth law.

### 2.4 Other routes, for the record

- **Slantwise/WCB top**: WCB air rises along moist isentropes to the upper troposphere (Browning; Wernli & Davies 1997; Emanuel
  1988 slantwise neutrality — NOT read). It sets the TOP of the whole Ns/As system, not the low liquid layer; it needs the
  baroclinicity the cell does not hold.
- **Field & Wood 2007's WCB rain law** (READ): `R_wcb = ρ₀q₀V_bl h_bl w_wcb/A_c = c⟨WVP⟩⟨V⟩`, c = 0.016 (mm day⁻¹, SI) over a
  2000 km circle — an Earth fit of the transient ascent's moisture flux; it explains the rain, not the depth.
- **Caution on the F ≈ 0 set** (not in the ruling's direction, stated for completeness): a cloud-topped mixed layer is driven by
  its own top's longwave cooling as well as by surface heating — Lilly 1968's model carries the radiative flux jump at cloud
  top (NOT re-read); Wood's review (READ): stratus forms "by radiative cooling of a moist clear layer … by lifting of moist
  airmasses in regions adjacent to fronts or over orography, and by warm advection of a moist layer over a cold surface";
  warm-advection stratus "most common over the storm track regions … 20–30 % of the time". Cold seas and winter land are
  exactly those places; the model's capped regime `z_i = 0.2F/Q_r` uses the surface term alone.

## 3. Earth readings (to check a law, never to tune it)

- **Liquid-layer depth in frontal stratiform clouds** (Korolev 2007, READ): median **470 m**, mean **660 m**; 55 % < 500 m,
  ~80 % < 1 km; max continuous liquid layer 4.5 km; overall distribution "very close to an exponential", gamma-like per
  temperature band; depth falls with temperature — below −25 °C "usually no more than 100 m"; ΔZ > 2 km layers have tops
  usually warmer than −10 °C; 17 % of layers have a warmer top than base (embedded inversions).
- **LWC/LWP**: deep layers 0.14 g m⁻³, LWP ≈ 0.14ΔZ; layer max mean 0.32 g m⁻³; Lewis 1947: supercooled noncyclonic stratus
  "will not exceed about 1.5 g m⁻³".
- **Stratocumulus/stratus** (Wood, encyclopedia chapter, READ): Sc "typically 200–400 m thick", tops 500–2000 m; stratus "often
  confined to closer to the surface, but can exist at many levels … with … warm fronts"; stratus covers ~10 % of Earth (12 %
  ocean, 5 % land), Sc ~20 % (23 % / 12 %) (Warren et al. 1986, 1988, SECOND-HAND).
- **Optical depth / tops (classification boundaries, not measurements)**: Field & Wood 2007 (READ) — low/mid/high by
  p_top > 710 / 440–710 / < 440 hPa, thin/medium/thick τ < 5 / 5–25 / > 25 (water); ISCCP's own Ns = mid-level (440–680 hPa)
  with τ > 23, St = low with τ > 23 (Rossow & Schiffer 1999, standard definition, NOT re-read). Cyclone composites: cloud-top
  temperature 258–267 K, high-cloud fraction 0.22–0.31 (Field & Wood Table 1).
- **Nimbostratus depth in km**: no measured climatology was reached in this pass (CloudSat's per-type statistics are in the
  product files, not its documents; Naud et al. 2012's warm-front composites only as abstract). The WMO says only "thick enough
  throughout to blot out the Sun" and "typically great vertical extent" (READ). Owed if a number is needed.

## 4. Horizontal structure of stratiform layers

- **Wood (chapter, READ):** "Stratus clouds do not generate their own mesoscale variability, but may exhibit such variability if
  it is imposed by the large scale flow"; "Stratus clouds also often have flat tops and relatively flat bases"; tops flatter than
  bases under subsidence; over land bases and tops vary alike.
- **Thickness vs water**: for a DEEP layer with constant LWC (Korolev), LWP ∝ h, so `σ_h/h̄ = FSD_LWP` directly; for an adiabatic
  layer LWP ∝ h², so `σ_h/h̄ ≈ ½ FSD_LWP` (DERIVED, small spread). The slab law (§1.2) interpolates.
- **Published spreads**: Barker 1996b, overcast Sc gamma **ν = 7.9** (FSD_τ = ν^{-1/2} = 0.36), broken Sc 1.2, scattered Cu 0.7
  (SECOND-HAND via Zhang et al. 2019, as in `docs/investigation/2026-12-19/cloud_form_sources.md` §1.6); Ahlgrimm & Forbes 2016,
  QJRMS 142, doi:10.1002/qj.2783 (ABSTRACT): warm BL-cloud liquid FSD "from 1.2 in the Tropics to 0.4 in the Arctic", a
  regime dependence beyond cloud fraction; Oreopoulos & Cahalan 2005 (ABSTRACT, via the same note): weaker near overcast.
  **Ice part of Ns/As — Hill, Hogan, Manners & Petch 2011** (QJRMS, CloudSat IWC; READ eqs. 5–7): overcast box of x km
  `FSD = 0.13·√(x^{2/3} − 1.41)·[(0.016x)^{1.10} + 1]^{−0.26}` (eq. 5; 1.41 = the 1.7 km minimum resolved scale^{2/3}, set to
  0 in a GCM); partly cloudy `(0.25 − 0.04c)·√((xc)^{2/3} − 1.41)·[(0.016xc)^{1.10} + 1]^{−0.26}` (eq. 6); layer thickness
  `FSD = A(Δz/0.24 km)^{0.11}` (eq. 7). FSD grows with scale (≈0.45 at 100 km, ≈0.58 at 1000 km, overcast; this note's
  arithmetic), falls sharply for overcast scenes.
- **No published σ_h/h̄ for nimbostratus** was found. Hill et al. 2015 (QJRMS 141, 1975, doi:10.1002/qj.2506) and Boutle &
  Morcrette 2014 (QJRMS 140, 583) give regime/scale FSD laws; their coefficients were not reached.

## 5. Ranking (1 = published, generic for any body, uses what the cell has)

1. **The condensation-balance layer** — depth by O'Gorman & Schneider 2009 eq. 1 / Fulks 1935 (READ / not read):
   base z_b = LCL; `q_s,ma(z_t) = q_s(z_b) − P/(εM)` along the undilute moist adiabat; P from Slingo's inverted cover; M = −ρ·D_s·h
   by continuity; ε = 1 (the WCB model's complete rain-out, stated). Water by the lifted slab with first-order rain-out (§1.2,
   DERIVED; it reproduces Korolev 2007's measured profiles): `f = 2(λ/D)[1 − (λ/D)(1 − e^{−D/λ})]`.
   Generic: g, c_p, L, R_d, R_v, p and the body's lapse all explicit. **Lacks:** (a) a lawful ascent where the rain is
   transient — the season-mean convergence underexplains Earth-like storm-track rain (§2.1), and D_s ≥ 0 with rain has no
   solution; (b) the depth h of the convergent layer; (c) λ = w·τ_p — no generic law; Korolev's λ ≈ 120 m (or ΔH_c 250–500 m)
   MARKED as an Earth reading; (d) ε for stratiform layers. Check against: Korolev's 470/660 m liquid depths, LWP ≈ 0.14ΔZ,
   f 5–10× below adiabatic for > 2 km.
2. **RH_c layer clouds** (Slingo 1987 / Sundqvist et al. 1989; NOT read) on an assumed RH profile. Published and generic in form,
   but RH_c is an Earth tuning (~0.8) and the depth would come from the assumed profile, not from the cell's r; r ≈ 0.6 in Earth's
   raining cyclones would draw nothing if spread uniformly.
3. **The sketch as stated** (adiabatic water; depth from the saturated column): refuted for deep layers by Korolev 2007 (READ),
   Kline & Walker 1951 (≤ 2/3, ABSTRACT), Lewis 1947 (snow depletes, READ), Wood 2005's balance (READ); valid only for thin
   (≲ 300–500 m), non-precipitating layers (Albrecht 1990; Korolev's 55 %; Lewis's snow-free stratus).

## References

- Albrecht, B. A., C. W. Fairall, D. W. Thomson, A. B. White, J. B. Snider, W. H. Schubert, 1990: Surface-based remote sensing of
  the observed and the adiabatic liquid water content of stratocumulus clouds. GRL 17, 89–92 (READ, pp. 89 and 91).
- Field, P. R., and R. Wood, 2007: Precipitation and cloud structure in midlatitude cyclones. J. Climate 20, 233–254,
  doi:10.1175/JCLI3998.1 (READ: §2e, §3, §8, Table 1; atmos.washington.edu/~robwood).
- Hill, P. G., R. J. Hogan, J. Manners, J. C. Petch, 2011: Parametrizing the horizontal inhomogeneity of ice water content using
  CloudSat data products. QJRMS (READ: eqs. 4–7, the author's manuscript headed "Q. J. R. Meteorol. Soc. 00: 1–10 (2011)";
  the journal's volume and pages not checked; met.reading.ac.uk/~swrhgnrj/publications/hill_fsd.pdf).
- Kline, D. B., and J. A. Walker, 1951: NACA TN 2306 (ABSTRACT, ntrs.nasa.gov 19810068851).
- Korolev, A. V., G. A. Isaac, J. W. Strapp, S. G. Cober, H. W. Barker, 2007: In situ measurements of liquid water content
  profiles in midlatitude stratiform clouds. QJRMS 133, 1693–1699, doi:10.1002/qj.147 (READ, whole).
- Lewis, W., 1947: Icing properties of noncyclonic winter stratus clouds. NACA TN 1391 (READ, scanned text).
- Merk, D., H. Deneke, B. Pospichal, P. Seifert, 2016: ACP 16, 933–952, doi:10.5194/acp-16-933-2016 (READ §2–4.1, Tables 1, 4).
- O'Gorman, P. A., and T. Schneider, 2009: The physical basis for increases in precipitation extremes in simulations of
  21st-century climate change. PNAS 106, 14773–14777, doi:10.1073/pnas.0907610106 (READ).
- Wood, R., 2005: Drizzle in stratiform boundary layer clouds. Part I. JAS 62, 3011–3033 (READ: abstract, §2b, §5 eqs. 5–6).
- Wood, R.: Stratus and stratocumulus (encyclopedia chapter, atmos.uw.edu/~robwood/teaching/535; READ).
- CloudSat 2B-CLDCLASS-LIDAR PDICD P1_R05 rev0, Table 3 (READ). WMO International Cloud Atlas, Nimbostratus pages (READ).
- Krueger, S., Univ. of Utah ATMOS 5310 "Precipitation rate" notes (READ; teaching material, not a source of data).
- NOT read (second-hand or standard): Fulks 1935 (MWR 63); Bannon 1948 (QJRMS 74); Kuhn 1953; Harrold 1973; Carlson 1998;
  Slingo 1987 (QJRMS 113, 899); Sundqvist, Berge & Kristjánsson 1989 (MWR 117, 1641); Lilly 1968 (QJRMS 94, 292); Rossow &
  Schiffer 1999 (BAMS 80, 2261); Barker 1996b (JAS 53, 2304); Boers et al. 2006; Kim et al. 2008; Ahlgrimm & Forbes 2016
  (abstract); Hill, Morcrette & Boutle 2015; Boutle & Morcrette 2014; Kessler 1969; Naud, Posselt & van den Heever 2012
  (abstract); Emanuel 1988; Wernli & Davies 1997; Manabe & Wetherald 1967.
