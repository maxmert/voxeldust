# Sea-floor surface sediment: the laws, the measured colours, the CC0 textures

Read-only research, 2026-12-01. Every number has its source. Each number carries one of these tags:
- **[T]** tabulated or stated in the source text. I read it myself.
- **[P]** read off a published plot by eye. Treat it as ±1–2 % reflectance.
- **[C]** computed by me from a downloaded spectrum or dataset. The script and method are stated.
- **[S]** secondary: the number comes from a review, wiki or search summary, not from the primary paper.
- **[U]** unverified: I could not reach the primary text. Do not build on it without checking.

Where I downloaded data to compute numbers, the copies sit in this same scratchpad
(`dl_opt/`, `dl_eco/`, `dl_pang/`, `dl_odp/`). `tools/bands.py` does linear interpolation at
464/549/612 nm and takes 1-nm band means over 400–500 / 500–600 / 600–700 nm.

---

## 1. The laws: what sediment lies where

### 1a. Hallermeier's closure depths (the sand's seaward limit)

**Inner limit, Hallermeier 1981.** This is the seaward edge of the "littoral zone", the zone of strong
wave-driven sand movement. Hallermeier, R.J. 1981, *A profile zonation for seasonal sand beaches from wave
climate*, Coastal Engineering 4:253–277.
- `d_l = 2.28 H_e − 68.5 H_e² / (g T_e²)` **[T via Coastal Wiki eq. 1; also environmentaltools docstring]**
- `H_e` is the significant wave height exceeded about 12 h per year (≈ 0.137 % of the time). `T_e` is the
  period that goes with it.
- Commonly `H_e ≈ H̄_s + 5.6 σ_s`, with H̄_s the annual mean significant height and σ_s its standard
  deviation. **[S]**: this is how a DTIC note cites Hallermeier 1978. The DTIC PDF itself returned 403.
- Grain size does not appear in the formula. It was fitted for fine to medium sand (0.16–0.42 mm). **[T, Coastal Wiki]**
- Sources:
  - https://www.coastalwiki.org/wiki/Closure_depth
  - https://environmentaltools.readthedocs.io/en/latest/_autosummary/environmentaltools.processes.closure_depth.html

**Birkemeier 1985.** These are the inner-limit coefficients refitted at Duck, NC. Birkemeier, W.A. 1985,
*Field data on seaward limit of profile change*, J. Waterway Port Coastal Ocean Eng. 111(3):598–602.
- `d_l = 1.75 H_e − 57.9 H_e² / (g T_e²)` **[T, Coastal Wiki eq. 4 and the docstring]**
- It gives a smaller depth than Hallermeier's formula. Udo et al. 2020 (Sci. Rep. 10:2987) report that
  Nicholls et al. found observed closure depths about 69 % of the Hallermeier estimate. **[S]**

**Outer limit (Hallermeier).** This is the seaward edge of the "shoal zone". Beyond it lies the "offshore
zone", where surface waves have negligible effect on the sand bed. The DTIC summary says: "the outer limit
denotes the limit of the shoal zone where waves will cause little sediment transport" **[S]**.
- Coastal Wiki gives the Hallermeier **1983** form as `h_out = 0.018 H_s T_s √( g / (d50 (s−1)) )`
  **[T, Coastal Wiki eq. 2]**. Here H_s and T_s are the mean significant height and period, d50 the median
  grain and s ≈ 2.65.
  - Source: Hallermeier 1983, *Sand transport limits in coastal structure design*, Proc. Coastal
    Structures '83, ASCE, 703–716.
- The commonly cited **1981** form is `d_i = (H̄_s − 0.3 σ_s) T̄_s (g / (5000 D))^0.5` **[U]**. I could not
  open the 1981 paper (DTIC ADA099717, 403).
  - Consistency check **[C]**: 0.018/√1.65 = 0.0140, against 1/√5000 = 0.01414. The two forms agree to
    1 %, apart from the (H̄ − 0.3σ) term.

**What it says about sand vs mud.**
- Hallermeier's zonation is a *sand-mobility* zonation:
  - littoral zone: d < d_l
  - shoal zone: d_l < d < d_i, where waves have "neither a strong nor negligible effect" on sand
  - offshore zone: d > d_i
- It does not predict mud itself. The mud boundary is the George & Hill law (1b).
- Typical US closure depths (USACE CIRP page) **[S]**: Atlantic ~12.2 m, Pacific ~15.2 m, Gulf and Great
  Lakes ~9.1 m.
  - https://webarchive.library.unt.edu/web/20161103073625/http://cirp.usace.army.mil/products/depth-of-closure.php

### 1b. Wave orbital velocity at the bed, threshold of motion, and the mud line

**Bed orbital velocity (linear theory).**
- `u_b = π H / (T sinh(k h))`, with the dispersion relation `ω² = g k tanh(k h)` and ω = 2π/T.
- The orbital diameter is `d0 = u_b T / π`.
- Wiberg & Sherwood 2008 (*Calculating wave-generated bottom orbital velocities from surface-wave
  parameters*, Computers & Geosciences 34:1243–1262) warn that the monochromatic formula with (H_s, T_p) is
  inaccurate except in very shallow water. They give the spectral method (a parametric spectrum from H_s and
  T_p), with MATLAB code. **[T abstract]**
  - https://pubs.usgs.gov/publication/70000034
- The game has the wind, so it can build the spectrum directly.

**Komar & Miller threshold under oscillatory flow.** **[T]**, read from the paper's own abstract (ICCE 1974,
Chapter 44, Komar, P.D. & Miller, M.C., *Sediment threshold under oscillatory waves*). The same equations
are in J. Sed. Petrol. 43:1101 (1973).
- For D < 0.05 cm (medium sand and finer; the boundary layer is laminar at threshold):
  `ρ u_m² / ((ρ_s − ρ) g D) = 0.21 (d0 / D)^(1/2)`
- For D > 0.05 cm (coarse sand and coarser):
  `ρ u_m² / ((ρ_s − ρ) g D) = 0.46 π (d0 / D)^(1/4)`
- Here u_m is the near-bed orbital velocity and d0 the near-bed orbital diameter.
- They also found that, with Jonsson's wave drag coefficient, the wave threshold data agree with the
  Shields and Bagnold curves.
- PDF: https://icce-ojs-tamu.tdl.org/icce/article/download/2939/2604/12618

**Critical Shields parameter, Soulsby 1997 / Soulsby & Whitehouse 1997.**
- `θ_cr = 0.30 / (1 + 1.2 D*) + 0.055 [1 − exp(−0.020 D*)]`
- `D* = [ g (s − 1) / ν² ]^(1/3) d50`
- Stated valid for D* > 0.1.
- **[T, secondary table]**: Salim et al. 2017, Earth Surf. Dynam. 5:399–415, Table of threshold formulas,
  citing Soulsby 1997 (*Dynamics of Marine Sands*, Thomas Telford, pp. 99–110) and Soulsby & Whitehouse 1997
  (*Threshold of sediment motion in coastal environments*, Proc. Combined Australasian Coastal Eng. and
  Ports Conf., Christchurch, 149–154).
  - https://esurf.copernicus.org/articles/5/399/2017/esurf-5-399-2017.pdf
- The wave bed stress needs a friction factor: `τ_w = ½ ρ f_w u_b²`.
  - Coastal Wiki quotes van Rijn's `f_w = exp[−6 + 5.2 (A_w/k_s)^(−0.19)]`, with a maximum of 0.3,
    `k_s = 3 d90` and `A_w = U_w T/(2π)` **[T, Coastal Wiki]**.
    - https://www.coastalwiki.org/wiki/Sediment_transport_formulas_for_the_coastal_environment
  - Soulsby's own f_w (1997) is **[U]** here.

**The sand–mud transition (the "mud line" on the shelf): the published law to use.** George, D.A. & Hill,
P.S. 2008, *Wave climate, sediment supply and the depth of the sand–mud transition: a global survey*, Marine
Geology 254:121–128.
- Definition **[T abstract]**: the sand–mud transition (SMT) is where the geometric mean grain size passes
  from > 63 µm to < 63 µm. An alternative definition is the transition from < 25 % mud to > 25 % mud.
- Data: 14 sites **[T]**.
- The result **[T]**: h_SMT correlates with *the depth at which the wave-induced bottom shear stress equals
  the critical erosion shear stress of the largest mud particles*, and also with significant wave height.
- There is **no** correlation with nearby rivers' sediment load: supply has a small effect, or the data
  could not show it. Shelf width and slope do not explain the residuals.
  - https://www.usgs.gov/publications/wave-climate-sediment-supply-and-depth-sand-mud-transition-global-survey
- In the reply to Guillén & Jiménez (Mar. Geol. 264:262–263, 2009), the authors agree that period *and*
  height must both enter. **[S]**
- **So the law is:** h_SMT is the depth where τ_w(H, T, h) equals τ_cr(D = 63 µm). It is a continuous field,
  computed from the same u_b and θ_cr as above.
- The paper does not state the wave statistic used (mean annual vs storm). It is **[U]**; read the paper
  before fixing it.

**Upper-slope mud line, Stanley & Wear 1978.** *The "mud-line": an erosion–deposition boundary on the upper
continental slope*, Marine Geology 28:M19–M29. doi:10.1016/0025-3227(78)90090-7.
- The authors are as commonly cited. The scilit record I reached gives no authors, so the attribution is
  **[U]**.
- A later abstract (Stanley, Addy & Behrens, AAPG) says the mud line "commonly occurs near, but is only
  rarely coincident with, the shelf-to-slope transition". It also says its shallowing is greater where
  sediment supply is large. **[S]**

**Finest grain that stays (winnowing).**
- No separate published "winnowing law" was found beyond inverting the threshold. Given (u_b, T) at the
  frequently exceeded waves, solve Komar–Miller (or θ_cr with τ_w) for D_crit.
  - Grains with D < D_crit are mobile and are winnowed if they are not re-supplied.
  - George & Hill's law is the special case D_crit = 63 µm.
- Cohesive mud (< ~20–30 µm, flocculated) has its own erosion threshold, outside Shields. I did not verify
  any number for it **[U]**.

### 1c. Shelf sediment: relict vs modern, and mud fed by rivers

**Relict sediment.** Emery, K.O. 1968, *Relict sediments on continental shelves of world*, AAPG Bulletin
52(3):445–464.
- About **70 % of the world's shelf area** is covered by relict sediment. The abstract also says that new
  detrital sediment from rivers or shore erosion should eventually prograde across the shelf and bury it.
- **[S]**: from the abstract as returned by search. The Datapages page itself returned 403.
  - https://archives.datapages.com/data/bulletns/1968-70/data/pg/0052/0003/0400/0445.htm
- Relict sand needs the sea-level history: the lowstand shorelines. The game marks this "sea level over the
  ages" as owed research.

**River dispersal systems.** Walsh, J.P. & Nittrouer, C.A. 2009, *Understanding fine-grained river-sediment
dispersal on continental margins*, Marine Geology 263:34–45.
- From 23 case studies they define five types **[T abstract]**:
  - estuarine-accumulation-dominated (EAD)
  - proximal-accumulation-dominated (PAD)
  - subaqueous-delta-clinoform (SDC)
  - marine-dispersal-dominated (MDD)
  - canyon-captured (CC)
- The type is predicted from **sediment load, mean significant wave height, tidal range and shelf width** at
  the mouth, by a hierarchical decision tree.
- Across > 100 river mouths, PAD and MDD are the most common.
- The abstract has no numeric thresholds. They are in the paper **[U]**.
  - https://manuscript.isc.ac/Inventory/10/2261838.htm

**Mud belts and depocentres.** **[T, Coastal Wiki "Coastal mud belt"]**
- The mechanism: "Coastal mud belts occur when fine sediments supplied by rivers cannot escape easily to deep
  water". Along-coast currents, upwelling fronts and salinity stratification confine them.
- Guyana coast (Amazon-fed):
  - about 1 400 km long
  - about 40 km wide, in water depths of 0–20 m
  - 20–25 mud banks, up to 5 m thick and 10–40 km long
  - more than 90 % of the wave energy is lost by viscous damping in the fluid mud
- East China Sea (Yangtze-fed): the mud belt sits at depths of 20–50 m, in a 10–40 m thick Holocene layer.
  - Liu et al. 2006, Cont. Shelf Res. 26:2141–2156: the clinoform extends **800 km** south from the
    Yangtze mouth.
  - Liu et al. 2007, Geomorphology 85:208–224: its volume is ~4.5 × 10¹¹ m³, about 32 % of the Yangtze mud
    delivered to the sea **[S]**.
- Source: https://www.coastalwiki.org/wiki/Coastal_mud_belt

### 1d. Carbonate factories

**Bosscher & Schlager 1992 light-limited growth.** *Computer simulation of reef growth*, Sedimentology
39:503–512.
- The formula, as quoted by CarboKitten.jl's documentation of the paper **[T, secondary]**:
  `G(z) = G_m tanh( I_0 e^(−k z) / I_k )`
- The parameter ranges the paper states:
  - G_m: 10–15 mm/yr (Macintyre 1977; Adey 1978; Davies 1983)
  - k: 0.04–0.16 m⁻¹ for oceanic waters (Jerlov 1976); reef waters fall in the same range
  - I_0: 2 000–2 250 µE m⁻² s⁻¹ at tropical midday
  - I_k: 50–450 µE m⁻² s⁻¹ (Chalker 1981; Wyman et al. 1987)
  - Source: https://mindthegap-erc.github.io/CarboKitten.jl/dev/bosscher-1992
- Another model cites I_0/I_k = 4.4 "from B&S 1992" **[S]**.
- **This fits the game's optics well.** The game already has Case 1 K_d. B&S's k is the diffuse attenuation
  of PAR, so `I_0 e^(−K_d,PAR z)` comes straight from the water model, not from a knob.

**Schlager's factories, via Reijmer 2021.** Reijmer, J.J.G. 2021, *Marine carbonate factories: review and
update*, Sedimentology 68:1729–1796. I read the text directly **[T]**:
- **T-factory (tropical).**
  - Growth "mainly depends on light and water temperature".
  - It is "more or less restricted to the tropical zone between 30°N and 30°S **or the 18 °C winter
    isotherm**".
  - Cold eastern-boundary currents and upwelling move that line (Peru, W Australia, Mauritania).
- **Euphotic depth:** today ~20 m (Persian Gulf, Singapore, W Caribbean), 40 m (GBR, Yucatán) and almost
  150 m (Pacific atolls), quoting Schlager 2005.
- **C-factory (cool-water, heterozoan).** It works poleward of 30° or of the 18 °C winter isotherm, tied to
  high productivity, upwelling and low temperature. The T/C transition lies at 25–30° N/S.
- **M-factory (microbial / mud-mound).** Its production window runs from sea level to > 1 000 m, best below
  the photic zone. It works in nutrient-rich thermocline waters or at seeps (Schlager 2003 AAPG abstract **[S]**).
- **Reijmer Table 2** (after Brookfield 1988, Nelson 1988 and others), tropical shelf model:
  - latitude 30°N–30°S
  - mean seawater temperature **> 23 °C**; the minimum column reads "about 14 °C" as extracted (odd;
    check the table **[U]**)
  - salinity normal to hypersaline
  - shelf gradient < 0.5 m/km
  - sedimentation 10 to > 1 000 cm/kyr
  - carbonate > 90 %
- **Reijmer Table 2**, New Zealand cool-water shelf:
  - 33–49°S
  - mean 13–19 °C, minimum 9–12 °C
  - sedimentation 1–15 cm/kyr, "often relict"
  - carbonate 50–100 %
- **Reijmer Table 4** (after Flügel 2010):
  - tropical carbonates: 30°N–30°S, warm water 18 to > 22 °C
  - temperate (cool-water): 30–50(60)°, mean ca. 10–18 °C, range > 10–25 °C
  - polar: > 50°, mean < 5–10 °C, range −1.5 to 16 °C
- PDF: https://pangea.stanford.edu/ftp/dunbar/PICRC-2022-IAEA-Training/Background/Reijmar%202021%20-%20Sedimentology%20-%20Marine%20carbonate%20factories%20%20Review%20and%20update.pdf

**Other temperature rules.**
- Photozoan vs heterozoan: the 20 °C line. James 1997 ("mostly below 20 °C" for heterozoan); Nelson 1988
  uses a mean annual surface isotherm of 20 °C **[S]**.
- Modern reefs need winter minimum temperatures above 18 °C **[S]**.
- Kleypas, McManus & Meñez 1999 (Am. Zool. 39:146–159) compiled reef limits for temperature, salinity,
  aragonite saturation, light and nutrients at ~1 000 reefs. The specific numbers (e.g. Ω_arag 3.28) are
  **[U]**.

### 1e. Deep pelagic sediment

**Definitions.** From Dutkiewicz et al. 2015, Data Repository **[T]**:
- An "ooze" is unconsolidated sediment with **> 30 %** skeletons of the named group: calcareous
  (foraminifera, pteropods, coccoliths), diatom, radiolarian or sponge spicules.
- "Clay" is clay-sized, with low carbonate and low biogenic content. It covers red clay, brown clay, zeolitic
  clay, hemipelagic clay and pelagic clay.
- "Transitional calcareous sediment" has < 30 % biogenic. "Transitional siliceous" covers mud and
  terrigenous mud.
- "Gravel" includes "diamicton, erratics, ice rafted exotics, and till". This is the glacial-marine class.

**Dutkiewicz, Müller, O'Callaghan & Jónasson 2015**, *Census of seafloor sediments in the world's ocean*,
Geology 43:795–798, doi:10.1130/G36883.1. Open access, CC-BY. I read the text directly **[T]**:
- Method: 14 399 cruise-report samples, mapped by a support vector machine. Lithologies making up > 70 % of
  the seafloor are predicted with up to 80 % accuracy.
- Compared with hand-drawn maps, calcareous sediment and clay each cover ~30 % more area. Diatom and
  radiolarian ooze cover ~25 % less.
- **Diatom ooze** sits at seafloor depths of **3 300–4 800 m**, under surface water at **0.9–5.7 °C** with
  salinity **33.8–34.0** PSS and high nutrients, especially silicate.
  - It is "not a reliable proxy for surface productivity".
  - Summer productivity there is modest: 230–840 mgC m⁻² d⁻¹ in the north, 175–260 mgC m⁻² d⁻¹ in the south.
  - Diatom ooze accumulates where competition from calcifiers and from terrigenous dilution is limited. It is
    "absent below high diatom chlorophyll areas near continents … diluted by terrigenous input".
  - Calcareous ooze takes over north of the 40°S belt, where salinity and temperature rise and silicate
    falls, above the CCD.

**Table DR2**: the inter-quartile ranges of the environmental parameters for each lithology **[T]**.

| | Clay | Calcareous ooze | Radiolarian ooze | Diatom ooze | Mixed ooze |
|---|---|---|---|---|---|
| Bathymetry (m) | 3431–5198 | **2818–4286** | 4144–5126 | 3300–4791 | 3359–4504 |
| Annual SST (°C) | 7.2–25.9 | **13.2–26.9** | 1.7–27.2 | **0.9–5.7** | 10.5–27.2 |
| Annual SSS (PSS) | 33.79–35.21 | 34.35–35.68 | 33.85–34.31 | 33.83–34.03 | 34.22–35.20 |
| NH-summer productivity (mgC m⁻² d⁻¹) | 215–634 | 211–611 | 209–360 | 232–840 | 407–773 |
| SH-summer productivity | 163–331 | 207–379 | 166–229 | 175–258 | 221–429 |
| Nitrate (µmol/L) | 0.23–6.94 | 0.23–6.87 | 0.55–25.59 | 18.72–25.31 | 0.34–9.80 |
| Silicate (µmol/L) | 1.81–6.62 | 1.59–4.19 | 2.75–21.54 | 9.06–34.55 | 2.98–5.59 |

- **Table DR1** (share by ocean, %) extracts with blank cells dropped, so the columns are ambiguous. The
  first two columns read clay / calcareous ooze **[T, alignment uncertain]**:
  - N Atlantic 27 / 36
  - S Atlantic 34 / 39
  - N Pacific **62** / 16
  - S Pacific 43 / 29
  - N Indian 40 / 33
  - S Indian 33 / 38
  - Southern Ocean 29 / 21
- Paper: https://www.earthbyte.org/webdav/ftp/Data_Collections/Dutkiewicz_etal_2016_G3/Dutkiewicz_Muller_etal_census_of_the_seafloor_Geology2015.pdf
- Supplement: https://www.earthbyte.org/webdav/ftp/papers/Dutkiewicz_etal_seafloor_lithology/Dutkiewicz_etal_census_of_seafloor_sediments_Geology_suppmat_2015.pdf
- Gridded map: ftp://ftp.earthbyte.org/papers/Dutkiewicz_etal_seafloor_lithology/

**Diesing 2020**, *Deep-sea sediments of the global ocean*, ESSD 12:3367. A random forest on the seafloor
below 500 m **[T]**:
- Area below 500 m:
  - calcareous 36.8 % (~121 × 10⁶ km²)
  - clay 31.0 %
  - radiolarian ooze 14.2 %
  - lithogenous 9.5 %
  - diatom ooze 8.5 %
- The top predictors are **surface maximum salinity, bathymetry and seafloor maximum temperature**. Next
  comes surface minimum silicate. Primary productivity and distance to shore matter little.
- Overall accuracy is 59.4 %.
- https://essd.copernicus.org/articles/12/3367/2020/essd-12-3367-2020.html

**CCD and lysocline.**
- Equatorial Pacific CCD **4.6 km at present**: Pälike et al. 2012, Nature 488:609–614, abstract **[T]**.
  It was ~3.0–3.5 km in the early Cenozoic. The NOC press release rounds it to 4.5 km.
- Pacific "about 4 200–4 500 m", 5 000 m under the equatorial upwelling; temperate and tropical Atlantic
  ≈ 5 000 m; Indian ≈ 4 300 m. **[S, Wikipedia, uncited there]**
- Britannica: the Atlantic CCD is ~500 m deeper than the Pacific's **[S]**.
- Archer 1996, *An atlas of the distribution of calcium carbonate in sediments of the deep sea*, Global
  Biogeochem. Cycles 10:159–174.
  - The lysocline is thicker in the Atlantic than the Pacific, because of the terrigenous delivery rate.
  - The %CaCO₃-vs-depth data: PANGAEA doi:10.1594/PANGAEA.56017.
- I found **no simple published closed-form "CaCO₃ % vs depth" law**. Carbonate content is a mass balance:
  rain × (1 − dissolved fraction) against dilution by clay and opal, with dissolution set by the carbonate-ion
  undersaturation below the lysocline. Archer 1996b, *A data-driven model of the global calcite lysocline*,
  is the published model **[U]**.

**Hemipelagic mud** (slopes and rises) and **glacial-marine diamict** (ice-rafted debris at high latitudes).
No quantitative law was researched here. Dutkiewicz's "gravel" class carries the ice-rafted debris; its
distribution would follow the climate's sea-ice and iceberg fields **[U]**.

### 1f. What the game's fields can drive, and what is missing

| Kind | Law | Game fields that suffice | Missing |
|---|---|---|---|
| Beach / shoreface sand vs offshore | Hallermeier d_l, d_i | wind → wave climate (H_e, T_e, H̄, σ), depth | the grain size (d50) for d_i. Could come from the rock record's sand supply |
| Sand vs mud (shelf) | George & Hill 2008: τ_w(H, T, h) = τ_cr(63 µm); Komar–Miller or Soulsby θ_cr | wind waves, depth | the wave statistic the paper used **[U]**; tidal and geostrophic currents (none in the game, so mud lines on tide-swept shelves will be too shallow) |
| Mud belts at mouths | Walsh & Nittrouer 2009 types; Coastal Wiki mechanism | river discharge (needs a sediment load, from the solve's erosion flux), wave height, shelf width | tidal range; along-shore current direction (could come from the wind) |
| Relict sand (≈70 % of shelves, Emery) | sea-level history | — | sea level over the ages (registered as owed) |
| Tropical carbonate (T) | Bosscher & Schlager tanh light law; 18 °C winter isotherm (Reijmer) | SST (by season), Case 1 K_d (light at the bed), depth | turbidity from river plumes (can come from discharge); aragonite saturation (Kleypas) needs carbonate chemistry |
| Cool-water carbonate (C) | Reijmer/Flügel temperature bands, nutrients | SST, latitude, depth | productivity and nutrients (not held) |
| Calcareous ooze vs clay | CCD (Pälike 4.6 km Pacific; ~5 km Atlantic) and the dilution balance | depth, SST, SSS (Dutkiewicz/Diesing drivers) | the ocean's carbonate chemistry and the carbonate rain. Today the only route is a **named Earth calibration** of the CCD depth |
| Diatom ooze | Dutkiewicz: SST 0.9–5.7 °C, SSS 33.8–34.0, high Si | SST, salinity (if the climate holds it) | surface silicate and nitrate |
| Radiolarian ooze | equatorial upwelling; depth 4.1–5.1 km below the CCD | SST, depth | upwelling and nutrients |
| Red (brown) clay | below the CCD, far from land | depth, shore distance | the CCD (above) |
| Glacial-marine diamict | ice rafting | climate's ice and sea-ice | iceberg flux and tracks |

The boundaries become continuous fields because each law is a continuous inequality on continuous inputs:
- `τ_w − τ_cr(63 µm)` for the mud line
- `G(z)` vs the terrigenous flux for the carbonate fraction
- depth − CCD, through a lysocline ramp

The sediment colour can then mix by component fractions. Werdell & Roesler 2003 use a *linear areal* mix of
albedos. An intimate grain mixture is non-linear (Hapke); that is not researched here.

---

## 2. Measured visible reflectance spectra

**Which quantity the game needs.**
- Maritorena et al.'s `A` is the bottom's *in-water irradiance reflectance*.
- Spectra measured **in situ under water** (the first block below) are directly that quantity.
- Lab spectra of *dry* powders, and spectra of *wet* cores measured in air, are not A. Turning a dry or
  wet-in-air spectrum into a submerged A is a separate step.
  - Lekner & Dorf 1988 (Appl. Opt. 27:1278–1280) and Twomey, Bohren & Mergenthaler 1986 (*Reflectance and
    albedo differences between wet and dry surfaces*, Appl. Opt. 25:431–437) model wet-in-air darkening.
  - I found no published law here for "wet-in-air → submerged" **[U]**.
- Balsam, Deaton & Damuth 1999 (Marine Geology 161:141–153) state that the L* difference between a dry sample
  and the same sample with 20 % water by weight is **greater than** the difference between dry samples with
  70 % and 5 % carbonate. **[T]** Water is a first-order effect.

### 2a. In-water bottom albedo spectra (directly usable as A)

The HydroLight HE5 bottom-reflectance library files I downloaded and integrated **[C from tabulated data]**.
Mirror: https://misclab.umeoce.maine.edu/ftp/classes/OO2011/incoming/Fernanda/HE5/data/botmrefl/

| File (HydroLight HE5) | Origin as stated in the file | R(464) | R(549) | R(612) | mean 400–500 | 500–600 | 600–700 |
|---|---|---|---|---|---|---|---|
| `avg_ooid_sand.txt` | "AVERAGE OOID SAND", in situ near Lee Stocking Island, Bahamas, CoBOP (Mazel & Lesser), 400–750 nm measured | **0.484** | **0.592** | **0.646** | 0.458 | 0.591 | 0.653 |
| `coral_sand.txt` | "CLEAN CORAL SAND" = the "sand" curve of **Maritorena, Morel & Gentili 1994, Fig. 6**, 390–800 nm | **0.356** | **0.455** | **0.530** | 0.338 | 0.456 | 0.563 |
| `avg_hardpan.txt` | "AVERAGE HARDPAN" (carbonate pavement), CoBOP Bahamas | 0.273 | 0.381 | 0.426 | 0.259 | 0.377 | 0.420 |
| `avg_dark_sediment.txt` | "AVERAGE DARK SEDIMENT" (carbonate sediment with microbial mats), CoBOP Bahamas | 0.196 | 0.287 | 0.343 | 0.187 | 0.287 | 0.317 |

- The files warn that the values below 400 nm and above 750–800 nm are extrapolated. The 400–700 nm range is
  measured.
- The OSOAA radiative-transfer code takes its bottom types 2–5 from the same Maritorena Fig. 6 **[S]**.

**Werdell & Roesler 2003**, *Remote assessment of benthic substrate composition in shallow waters using
multispectral reflectance*, L&O 48(1, part 2):557–567.
- Discrete samples, Cary 3E spectrophotometer with integrating sphere, 300–850 nm.
  - The wet or dry state of the samples is **not stated** **[U]**: Chl a was "expressed per sample dry
    weight", but the albedo samples' state is not given.
- The brightness and the red/blue ratio A700:A400, quoted in the text **[T]**:
  - **temperate (Long Island Sound) clay/silt: 5 %, ratio 1.2** (spectrally flat; 70 % of grains < 70 µm)
  - **temperate mineral sand: 8 %, ratio 1.8** (84 % of grains > 250 µm; quartz, feldspar, mica)
  - **tropical (Exuma, Bahamas) carbonate sand: 40 %, ratio 2.2**
- "The tropical sand albedo is brighter but not whiter, despite the appearance to the eye."
- The temperate sediments darken and flatten because of bacterial and organic coatings. Combustion (550 °C)
  brightens them (their Fig. 5C).
- In situ derived albedos ranged 2–25 % (LIS) and 2–40 % (Exuma) **[T]**.
- https://pace.oceansciences.org/docs/lno2003481part20557.pdf

**Lee et al. 1999** (Appl. Opt. 38:3831–3843):
- The bottom albedo is the sand albedo *shape* times a free brightness B, with `B = r(550)`. Their starting
  value is B = 0.2 ("equivalent to r(550) = 0.2") **[T]**.
- The shape table itself is in Lee et al. 1998 / 1999 and was not extracted **[U]**.
- https://misclab.umeoce.maine.edu/ftp/classes/OO2015/Readings/Lee_HS_shallow_waters2_AO1999.pdf

**Hochberg, Atkinson & Andréfouët 2003** (RSE 85:159–173):
- 13 100 in-situ spectra of 12 reef bottom types, 400–700 nm.
- I could not reach the full text, so no sand number from it **[U]**.

**Louchard et al. 2003** (L&O 48:511–521):
- The spectral library is built from measured sediment, seagrass and pavement reflectance at Lee Stocking
  Island. Its numbers were not reached **[U]**.
- The CoBOP HydroLight files above come from the same campaign.
- The companion L&O papers:
  - Zhang, Voss, Reid & Louchard 2003 (BRDF of Bahamas sediments, 400–1 000+ µm grains): natural sediments
    are "almost Lambertian" under normal illumination.
  - Decho et al. 2003: microbial EPS reduces ooid-sand reflectance.

### 2b. Dry laboratory spectra (ECOSTRESS 1.0; directional-hemispherical, in air, dry) **[C]**

URL pattern: `https://speclib.jpl.nasa.gov/ecospeclibdata/<file>`

| ECOSTRESS file | Sample | R(464) | R(549) | R(612) | 400–500 | 500–600 | 600–700 |
|---|---|---|---|---|---|---|---|
| `mineral.silicate.tectosilicate.medium.vswir.ts-1a.jpl.beckman.spectrum.txt` | Quartz, rock crystal, 45–125 µm | 0.828 | 0.834 | 0.834 | 0.826 | 0.834 | 0.835 |
| `…ts-1d.jpl.beckman…` | Quartz, milky, 45–125 µm | 0.855 | 0.865 | 0.866 | 0.852 | 0.864 | 0.867 |
| `mineral.carbonate.none.fine.vswir.c-3a.jpl.beckman.spectrum.txt` | Calcite (travertine) 0–45 µm | 0.743 | 0.791 | 0.812 | 0.730 | 0.791 | 0.821 |
| `mineral.carbonate.none.coarse.vswir.c-3a.jpl.beckman.spectrum.txt` | Calcite (travertine) 125–500 µm | 0.581 | 0.687 | 0.744 | 0.556 | 0.687 | 0.766 |
| `soil.entisol.quartzipsamment.none.all.87p706.jhu.becknic.spectrum.txt` | Brown to dark brown (iron-coated) quartz sand, coastal plain, MD | 0.065 | 0.139 | 0.183 | 0.054 | 0.139 | 0.204 |
| `soil.aridisol.torripsamment.none.all.90p0142.jhu.becknic.spectrum.txt` | Very dark greyish-brown loamy sand | 0.065 | 0.117 | 0.162 | 0.055 | 0.119 | 0.187 |
| `soil.entisol.torripsamment.none.all.0015.jhu.becknic.spectrum.txt` | White gypsum dune sand (White Sands; *gypsum, not quartz*) | 0.598 | 0.711 | 0.767 | 0.566 | 0.709 | 0.779 |
| `rock.sedimentary.limestone.fine.all.limestone_6.jhu.becknic.spectrum.txt` | Argillaceous limestone, a lithified "globigerinid ooze" with clay and hematite, 0–75 µm powder | 0.344 | 0.431 | 0.480 | 0.330 | 0.427 | 0.506 |
| `…limestone_5…` | Lithographic (micritic) limestone powder | 0.584 | 0.737 | 0.791 | 0.561 | 0.730 | 0.807 |
| `…limestone_4…` | Oolitic limestone powder | 0.304 | 0.356 | 0.379 | 0.297 | 0.354 | 0.390 |
| `…limestone_1…` | Fossiliferous limestone powder | 0.432 | 0.586 | 0.641 | 0.408 | 0.576 | 0.663 |
| `rock.sedimentary.shale.coarse.all.shale_1.jhu.becknic.spectrum.txt` | Arenaceous shale (quartz in kaolinite/illite clay), 500–1 500 µm | 0.186 | 0.201 | 0.220 | 0.180 | 0.203 | 0.227 |

**What ECOSTRESS lacks.**
- There is no "calcareous ooze", "marine mud" or "diatom ooze" entry. The soil list (69) and the water list
  (9: seawater, sea foam, snow, ice) were checked in full.
- **USGS splib07** has the beach-sand and seawater entries I wanted to check. Every route to it
  (crustal.usgs.gov, ScienceBase) is behind a Cloudflare challenge or 403, so **no splib07 sample ID or value
  is given here**.
  - Landing page: https://www.usgs.gov/labs/spectroscopy-lab/science/spectral-library
  - The project has read splib07a before (the grass and lichen notes), so a local download route may exist.

### 2c. Deep-sea sediment (wet split cores, measured in air on board)

**ODP Leg 175** (SW African margin), Chapter 23: Vidal, Brüchert & Shipboard Scientific Party, *Regional and
stratigraphic patterns in color reflectance of sediments from Leg 175*.
- Shipboard spectrophotometer, 400–700 nm in 10-nm steps, on the cores; that is, wet sediment.
- Values from Fig. 2 **[P]**:

| Lithology (hole, depth) | ~R(400) | ~R(464) | ~R(549) | ~R(612) | ~R(700) |
|---|---|---|---|---|---|
| Nannofossil ooze (1085A-26X-1, 232 mbsf) | 13–17 % | 17–22 % | 20–27 % | 20–27 % | 20–27 % |
| Clayey nannofossil ooze (1081A-46X-1) | 6–8 % | 9–11 % | 11–16 % | 11–16 % | 11–16 % |
| Clay-rich diatom ooze (1084A-44X-3) | ~7 % | ~8 % | ~10 % | ~11 % | ~14 % |
| Clay, Congo fan (1076A-4H-2) | 7–12 % | 8–12 % | 8–13 % | 8–12 % | 7–12 % (flat) |
| Organic-rich diatom-rich clay (1084A) | 3–5 % | 3–5 % | 4–6 % | 4–6 % | 5–7 % |

- The text says: carbonate-rich (> 20 wt %) sediment "show[s] high color reflectance regardless of
  wavelength band". Clays are low, slightly higher in 550–700 nm. Diatom-rich layers show an inflection at
  650 nm.
- https://www.iodp.tamu.edu/publications/175_IR/chap_23/c23_3.htm
- Figure: https://www.iodp.tamu.edu/publications/175_IR/chap_23/c23_f2.htm

**IODP shipboard colorimetry** (SHMSL spectrophotometer on wet split-core halves; CC-BY via PANGAEA). Medians
of the uppermost sediment **[C]**. Y is the CIE luminance reflectance in %.

| Hole | Water depth | Setting | Interval | median L* | median Y | a*, b* |
|---|---|---|---|---|---|---|
| 321-U1338A | 4 211 m | equatorial Pacific (PEAT), biogenic (nannofossil/radiolarian) ooze **[U: lithology from the expedition, not read here]** | 0.05–1.5 m | **55.0** (IQR 48–62) | **22.9 %** | 4.2, 16.7 |
| same | | | 0.05–50 m | 60.3 | 28.4 % | −0.9, 6.1 |
| 329-U1365C | 5 697 m | South Pacific Gyre, (metalliferous) pelagic **brown clay** **[U: lithology]** | 0.05–1.5 m | **35.2** (IQR 33–37) | **8.6 %** | 7.0, 14.9 |
| same | | | 0.05–5 m | 29.9 | 6.2 % | 6.5, 13.0 |

- The datasets: https://doi.pangaea.de/10.1594/PANGAEA.824677 (U1338A) and
  https://doi.pangaea.de/10.1594/PANGAEA.825725 (U1365C).
- 329-U1368E (3 741 m, PANGAEA.825256) gives L* 36.7 at 0–5 m. Its lithology is not verified
  (probably metalliferous-clay-rich ooze), so it is not used.
- Purely as a guide **[C]**, converting the median XYZ to linear sRGB, assuming D65, gives:
  - U1338A, 0–1.5 m: R 0.30, G 0.22, B 0.14
  - U1365C, 0–1.5 m: R 0.13, G 0.08, B 0.04
  These are approximations to band reflectances, not measured bands.

**Lightness and carbonate (Balsam et al. 1999)** **[T]**.
- Lightness tracks carbonate only over short spans at one site.
- White non-carbonate components (opal, kaolinite) keep sediment light. Hematite, pyrite and organic matter
  darken it.
- Balsam & Deaton 1991's carbonate factor correlated with carbonate at only r = 0.44.
- Water darkens strongly (see above).
- Paper: Marine Geology 161:141–153. Copy: https://www.isterre.fr/IMG/pdf/7._balsam_1999.pdf

### 2d. Summary: a starting palette by sediment kind

| Kind | Best measured source | Measurement state | ~R at 464 / 549 / 612 nm |
|---|---|---|---|
| Ooid / carbonate sand (tropical) | HydroLight `avg_ooid_sand` (CoBOP, in situ) | in water: use directly as A | 0.48 / 0.59 / 0.65 **[C]** |
| Coral sand (lagoon) | Maritorena et al. 1994 Fig. 6 via HydroLight `coral_sand` | in water | 0.36 / 0.45 / 0.53 **[C]** |
| Tropical carbonate sand, mean brightness | Werdell & Roesler 2003 | discrete samples (state unstated) | 40 % mean, A700:A400 = 2.2 **[T]** |
| Temperate quartz-feldspar sand | Werdell & Roesler 2003 | as above | 8 % mean, A700:A400 = 1.8 **[T]** |
| Temperate clay/silt (terrigenous mud) | Werdell & Roesler 2003 | as above | 5 % mean, ratio 1.2 (flat) **[T]** |
| Carbonate sediment with microbial film | HydroLight `avg_dark_sediment` | in water | 0.20 / 0.29 / 0.34 **[C]** |
| Clean quartz grains (dry, mineral end-member) | ECOSTRESS ts-1a / ts-1d | dry powder | 0.83–0.87, flat **[C]** |
| Calcite (dry end-member) | ECOSTRESS c-3a fine / coarse | dry powder | 0.74/0.79/0.81 (fine); 0.58/0.69/0.74 (coarse) **[C]** |
| Calcareous (nannofossil) ooze | ODP 175 1085A (wet core); IODP U1338A | wet, in air | ~0.19 / ~0.23 / ~0.23 **[P]**; Y ≈ 23 % (L* 55) **[C]** |
| Diatom ooze (clay-rich) | ODP 175 1084A-44X-3 | wet, in air | ~0.08 / ~0.10 / ~0.11 **[P]** |
| Red / brown pelagic clay | IODP U1365C | wet, in air | Y ≈ 6–9 % (L* 30–35), reddish (a* ≈ 7, b* ≈ 13–15) **[C]** |
| Terrigenous clay (continental margin) | ODP 175 1076A | wet, in air | ~0.08–0.12, flat **[P]** |

**Not found or not verified.**
- A wet intertidal mudflat spectrum with absolute values. Adam et al. 2009 (EARSeL) regress mud and moisture
  content on reflectance but publish no absolute spectra in the text.
- A siliceous (diatom) ooze lab spectrum.
- Any USGS splib07 entry.

---

## 3. CC0 texture candidates (names and URLs only; nothing downloaded)

### ambientCG (CC0)

- The resolutions and real-world sizes come from the ambientCG v2 API (`downloadData`, `dimensionsData`).
- A size of "?" means the API gave none.
- All entries listed are height-field photogrammetry.
- Page URL: `https://ambientcg.com/a/<ID>`.

**Sandy seabed / plain sand.**
- Ground054: 16K, 3.5 m
- Ground055L: 16K, 3.0 m
- Ground055S: 16K, 1.5 m
- Ground101 ("fine, smooth, uniform, white sand"): 8K
- Ground092A (dry white coastal sand): 8K
- Ground027 / Ground033 / Ground052 (white beach sand): 8K; Ground052 is 2.0 m
- Ground080 (yellow-brown beach): 8K

**Rippled sand (wave or wind ripples).**
- Ground095A / 095B / 095C ("waves, wavy, wet, muddy sand"; the best match for wave-rippled sand under
  water): 8K / 8K / ?
- Ground096A / 096B / 096C ("waves, wavy", dry, white): 8K / 8K / ?
- Ground097, Ground098 (wavy beach sand): 8K
- Ground093A/B/C (eroded, "dune, windy"): 8K

**Wet sand.**
- Ground057 (smooth wet beach): 8K
- Ground059 (wet beach): 8K, 1.8 m
- Ground061 (wet beach): 16K
- Ground092B (wet white): 8K
- Ground094A/B/C (damp sand to mud): 8K

**Mud / tidal mud.**
- Ground025 (wet clay mud): 8K
- Ground026 (flat smooth clay mud): 8K
- Ground083 (wet river mud and sand, with water): 8K
- Ground100 (wet riverbed mud): 8K
- Ground050 (mud with puddle): 8K, 2.0 m
- Ground051 (dark mud): 8K, 2.0 m
- Ground049A (mud): 8K, 2.0 m
- Ground036 (mud): 8K
- Ground029, Ground054 (beach mud and sand)

**Shell sand / coral sand.**
- Ground056 (beach sand with shells): 8K, 1.6 m
- Ground060 (beach, ocean, shells): 8K
- Shells001 (beach shells): 8K

**Pebbly seabed.**
- Gravel041 (beach pebbles): 8K
- Gravel042 (shore pebbles): 16K
- Gravel014 (pebbles in sand): 16K
- Gravel035 (riverbed): 16K, 1.9 m
- Gravel036L (riverbed with sand): 16K
- Ground034 / Ground035 (beach sand with pebbles and rocks): 8K

### Poly Haven (CC0)

- Resolution is from the Poly Haven API (`max_resolution`); real-world size is from `dimensions`, in mm.
- Page URL: `https://polyhaven.com/a/<id>`.

**Sand.**
- `aerial_sand`: 8K, 15 m
- `aerial_beach_01` ("wavy"): 8K, 30 m
- `aerial_beach_02` (flat): 8K, 20 m
- `coast_sand_01`: 8K, 15 m
- `coast_sand_02`: 8K, 15 m
- `dense_sand`: 8K, 1.8 m
- `park_sand`: 8K, 2 m

**Wet / rippled sand.**
- `damp_beach_sand`: 8K, 2.0 m
- `damp_beach_sand_02` ("tidal, striated"): 8K, 1.87 m
- `damp_sand`: 8K, 2.04 m

**Shell / coral sand.**
- `coral_ground_02` (tagged "reef, exposed seabed, sand"): 8K, 2 m
- `coral_gravel`: 8K, 2 m
- `coast_sand_03` (sand, pebbles, coral, debris): 16K, 3 m
- `coast_sand_04` (pebbles, sand, coral): 8K, 3.94 m

**Mud.**
- `brown_mud_03` ("wet soil, muddy surface"): 8K, 1.3 m
- `brown_mud_02`: 8K, 1.3 m
- `mud_cracked_dry_riverbed_002` (dry): 8K, 2 m
- `rocks_ground_08` (damp mud, scattered rocks): 8K, 3 m

**Pebbly seabed.**
- `river_small_rocks`: 16K, 2.9 m
- `ganges_river_pebbles`: 16K, 2.16 m
- `dry_river_pebbles`: 8K, 2 m
- `sandy_gravel`: 8K, 2.1 m
- `sandy_gravel_02`: 16K, 2.53 m
- `gravelly_sand`: 16K, 2.48 m
- `clean_pebbles`: 8K, 2 m

### Not found as CC0
- No true sub-aqueous "sea floor" scan on either site.
- No ooid sand.
- No dark pelagic clay. That is deep-sea; no sunlight reaches it, and it is drawn by its law colour only.

---

## Sources I could not reach (named so nobody repeats the attempt blindly)
- DTIC PDFs (Hallermeier 1981 CETA 81-2, ADA099717; CHETN AD1006484): 403.
- PMC, Nature and Springer full texts: bot challenge or login.
- USGS splib07 (crustal.usgs.gov, ScienceBase): Cloudflare challenge / 403.
- AAPG Datapages (Emery 1968; Komar & Miller 1973 abstract): 403.
- The OSOAA bottom-reflectance file at frouingroup.ucsd.edu: connection refused.
- The 4TU OPeNDAP server holding Nolet et al. 2014's 1-nm dry/wet Sand Motor spectra: connection timeout.
  - Dataset: https://data.4tu.nl/articles/dataset/Laboratory_spectroscopy_experiment_Spectral_reflectance_of_beach_sand_as_function_of_surface_moisture_content_with_sample_of_beach_sand_collected_from_the_Sand_Motor_the_Netherlands/12706415
  - The sample is quartz with some feldspar; mean grain 324 µm, median 288 µm.
  - This is the best published dry→wet series for one quartz sand. Worth a retry.
