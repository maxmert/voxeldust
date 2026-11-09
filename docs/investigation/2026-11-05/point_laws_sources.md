# The point laws' sources (L2's bench, ruling B190)

Read-only literature pass, 2026-11-05/06. Each item gives the published form, its constants and units, the data it was
fitted on, the citation, how it was read, and one line on its use at a 16 m cell. "Read at source" means the primary
paper's own text (or the authors' own manuscript or dissertation copy) was read; "secondary" means a later paper or a
code package that cites the primary was read instead. Fits marked **(our fit)** were computed here from a published
table. They are not published laws.

---

## 1. DiBiase, Heimsath & Whipple 2012: rock exposure against erosion rate and slope (San Gabriel Mountains)

**Citation.** DiBiase, R. A., Heimsath, A. M. & Whipple, K. X. (2012). Hillslope response to tectonic forcing in
threshold landscapes. *Earth Surface Processes and Landforms* 37(8), 855–865. doi:10.1002/esp.3205.

**Read.** At source through the first author's PhD dissertation (Arizona State University 2011, chapter 3, the same paper
before publication, with its Table 3.2). The published ESPL text was not reachable, so its final numbers may differ
slightly.

**The metric (not a law).** The Rock Exposure Index is REI = the percentage of 1 m DEM cells, inside an area, whose local
slope is steeper than S\* = 45°. Local slope is the dip of a 3×3 m plane. REI was calibrated against bedrock mapped on
1 cm panoramic photographs over eight 100 × 100 m patches. S\* = 45° gave the best linear fit (R² = 0.99). The fitted line
printed on the dissertation's Fig. 3.3 is y = 1.22x, with x = % rock mapped and y = % slopes > S\*. The text attributes the
departure from 1:1 to outcrops gentler than 45°, which would push the slope the other way. Treat the 1.22 as uncertain.

**The relations.** The paper fits no functional form of REI against E. It gives data and a description:
- Catchments with mean slope S̄ < ~30° have almost no exposed rock. Above 30°, REI rises strongly and roughly linearly with
  S̄. Heimsath et al. 2012 report R² = 0.95 for this linear rise.
- Catchments eroding slower than 150 m/Myr are nearly entirely soil-mantled (REI ≈ 0.1 %). For steep catchments
  (S̄ > 30°), REI rises "approximately linearly" with E, with considerable scatter. The highest value is about 29 % at
  E ≈ 1 000 m/Myr.
- Modal slope holds at 35–38° because of angle-of-repose debris wedges above the outcrops.

**The data (Table 3.2, 20 catchments of 1.2–3.8 km²; E from detrital ¹⁰Be in m/Myr; S̄ and REI from the 1 m LiDAR):**

| E (m/Myr) | S̄ (°) | REI (%) | | E (m/Myr) | S̄ (°) | REI (%) |
|---:|---:|---:|---|---:|---:|---:|
| 42 | 16.2 | 0.1 | | 541 | 38.0 | 16.7 |
| 98 | 20.2 | 0.1 | | 591 | 39.6 | 20.7 |
| 106 | 22.2 | 0.1 | | 611 | 39.8 | 21.3 |
| 150 | 28.1 | 1.7 | | 668 | 36.1 | 10.0 |
| 253 | 37.5 | 11.6 | | 711 | 36.9 | 12.4 |
| 256 | 31.8 | 2.5 | | 736 | 42.0 | 26.1 |
| 279 | 32.4 | 8.3 | | 907 | 41.8 | 24.9 |
| 343 | 33.0 | 5.0 | | 1006 | 42.7 | 28.6 |
| 434 | 35.7 | 8.2 | | 435 | 35.6 | 4.8 |
| 465 | 37.8 | 16.8 | | 493 | 33.8 | 6.8 |

**(our fit)** Ordinary least squares on the 16 catchments with S̄ > 30°:
- REI(%) = −2.2 + 0.0298·E (E in m/Myr), r² = 0.64.
- REI(%) = −72.1 + 2.32·S̄ (S̄ in degrees), r² = 0.91. The line is zero at 31°.

Both fits are of the SGM alone and use the 1 m slope metric.

**Confidence.** Read at source (dissertation). No published coefficients exist for REI(E).

**16 m cell.** REI is a share over an area of at least 100 m, built from 1 m slopes. It describes a 16 m cell's
neighbourhood, never the cell's own slope.

---

## 2. Heimsath, DiBiase & Whipple 2012: soil production limits and the shift to bedrock

**Citation.** Heimsath, A. M., DiBiase, R. A. & Whipple, K. X. (2012). Soil production limits and the transition to
bedrock-dominated landscapes. *Nature Geoscience* 5, 210–214. doi:10.1038/ngeo1380.

**Read.** At source: the authors' PDF, with its Supplementary Information and the data table of 58 samples.

**Soil production functions (Fig. 3).** SPR is in m/Myr and H (soil thickness) in cm. Both are variance-weighted fits.

| Setting | Fit | P0 | h0 |
|---|---|---:|---:|
| Average slope < 30°, gentle convex ridges; samples with zero depth excluded | SPR = (170 ± 10)·e^(−0.031·H) | 170 m/Myr | 0.32 m |
| Average slope > 30°, 11 samples under thin soils | SPR = (370 ± 40)·e^(−0.027·H) | 370 m/Myr | 0.37 m |

The 58 samples were taken from beneath soil or flush with the bare surface, across catchments whose erosion rates span two
orders of magnitude (35 to about 1 000 m/Myr). On steep slopes, point SPRs reach about 600 m/Myr (sample SG-07-045: 594
m/Myr on a 45° slope). Bare points sit below the exponential fit. Pelletier's re-analysis (esurf-2016-37 preprint,
doi:10.5194/esurf-2016-37) gives the mean of the bare points as 183 m/Myr for S < 30° and 207 m/Myr for S > 30°.

**The exposure transition.**
- Threshold slopes and landslide-dominated erosion begin at E ≈ 200 m/Myr, roughly SPmax of the gentle sites.
- Below E ≈ 200 m/Myr, catchments are nearly entirely soil-mantled. Above it, REI is clearly higher but scattered
  (Fig. 2b; the same catchments as item 1).
- **No sudden transition to bedrock.** Their stochastic landslide model keeps more than 80 % soil cover even when the
  landslide erosion rate is 4× the model's SPR of 200 m/Myr (E ≈ 1 000 m/Myr).
- Across the global compilation (Fig. 4b), SPmax rises with catchment-mean E. The paper fits no equation to it.

**The landslide model (Methods and SI).** No closed form is published. The setup:
- A 10 m grid, 5 × 5 km, stepped at 0.5 yr for 10⁵ yr.
- Landslides placed by a Poisson process. Sizes follow a bounded power law using Lavé & Burbank's (2004) SGM area–depth
  scaling.
- The landslide erosion rate is E_L = E − SPR, with SPR fixed at 200 m/Myr.
- A cell is "bedrock" if its last landslide was less than T_soil = 1 000 yr ago. The authors call this soil-formation time
  "only a rough estimate".

**Derived here, not in the paper.** A Poisson process gives the fraction younger than T as
f_bare = 1 − exp(−E_L·T_soil / d̄), where d̄ is the area-weighted mean landslide depth. Their reading (f ≈ 0.2 at
E_L = 800 m/Myr) implies d̄ ≈ 3.6 m.

**Confidence.** Read at source.

**16 m cell.** The SGM soil production constants are the same kind of constant as the game's adopted P0 and h0. The
exposure result is a mechanism (stochastic landslides) plus a regrowth time, not a fitted share.

---

## 3. Other published relations for the bare-rock share, and which suits a 16 m cell

### 3a. DiBiase et al. 2023: the only published functional form found

**Citation.** DiBiase, R. A., Neely, A. B., Whipple, K. X., Heimsath, A. M. & Niemi, N. A. (2023). Hillslope morphology
drives variability of detrital ¹⁰Be erosion rates in steep landscapes. *Geophysical Research Letters* 50(16),
e2023GL104392. doi:10.1029/2023GL104392.

**Read.** At source: the accepted manuscript on NSF PAR. The equation symbols were images and are named here by their
definitions in the text.

**Equations.**
- Eq. 3: S̄ = (1 − f_rock)·S̄_soil + f_rock·S̄_rock
- Eq. 4: f_rock = 0 for S̄ < S\*, and f_rock = (S̄ − S\*)/(S_c,rock − S\*) for S̄ ≥ S\*
- Eq. 5: S̄_rock = S_rock,0 + (S_c,rock − S_rock,0)·(S̄ − S\*)/(S_c,rock − S\*) for S̄ ≥ S\*

Here S̄ is the catchment-mean hillslope angle on a 5 m DEM. The soil part follows Roering et al. 2007 (item 3b). The
form reaches f_rock = 1 at S̄ = S_c,rock, which is a physical end, not a cap.

**Constants** (calibrated to Neely et al. 2019; angles in degrees):

| Constant | Meaning | Value |
|---|---|---:|
| S\* | onset of systematic bedrock exposure | 35° |
| S_c,soil | critical slope for soil | 45° |
| S_rock,0 | mean slope of bare rock at onset | 42° |
| S_c,rock | mean angle of an entirely bare hillslope | 50° |
| K | soil transport coefficient | 18 m²/kyr |
| L_H | hillslope length | 100 m |
| ρr/ρs | rock to soil density ratio | 2 |

**Fitted range.** 120 ¹⁰Be catchments in the SGM, 0.09 km² and larger, with E from 0.03 to 2.6 mm/yr. Mean slope tracks
erosion rate up to 47°.

### 3b. Roering, Perron & Kirchner 2007: soil-mantled mean slope against erosion rate

**Citation.** *EPSL* 264, 245–258. doi:10.1016/j.epsl.2007.09.035.

**Read.** Secondary, as restated in Neely 2019 Eq. 1 and DiBiase 2023 Eq. 1–2.

**Equations.**
- E\* = 2E·(ρr/ρs)·L_H / (K·S_c)
- S̄_soil = S_c·(1/E\*)·[√(1+E\*²) − ln(½(1 + √(1+E\*²))) − 1]

Slopes are gradients (m/m). These come from the nonlinear flux q_s = −K·S/(1 − (S/S_c)²) (Roering et al. 1999). The
relation maps E to a slope relative to S_c. It says nothing about rock share.

### 3c. Neely et al. 2019: the calibration of 3a and the role of rock strength

**Citation.** Neely, A. B., DiBiase, R. A., Corbett, L. B., Bierman, P. R. & Caffee, M. W. (2019). Bedrock fracture
density controls on hillslope erodibility in steep, rocky landscapes with patchy soil cover, southern California, USA.
*EPSL* 522, 186–197. doi:10.1016/j.epsl.2019.06.011.

**Read.** At source: the authors' manuscript on NSF PAR.

**Method.** Rock and soil were mapped on orthophotos over 29 headwater catchments of 1–4 km². Local slope is a plane fit
over a 15 m diameter window of the 1 m lidar.

**Findings.**
- Below a catchment mean of 35°, exposure is only occasional tors.
- Above 35°, f_rock is linear in S̄ (r² = 0.81 in the SGM, 0.73 in the San Jacinto Mountains, NSJM). Extrapolated to
  f_rock = 1 at **49° (SGM)** and **57° (NSJM)**.
- Bedrock spacing is about 5× denser in the SGM, so the more fractured rock bares at a lower angle.
- Exposure begins at E ≈ 0.2 mm/yr in the SGM and 0.1 mm/yr in the NSJM.
- Even the fastest catchments (SGM 2.2 mm/yr, NSJM 0.6 mm/yr) keep soil on **30–50 %** of their hillslopes.
- At the 15 m slope scale, soil-mantled ground averages 37° (SGM) and 39° (NSJM). Bare rock averages 45° and 48°.

### 3d. Others checked and found unsuitable as a share law

- **Larsen et al. 2014** (*Science* 343, 637–640, doi:10.1126/science.1244908; read at source). Southern Alps of New
  Zealand. Soil production is 0.1–2.5 mm/yr. The fits are P = 1.71·e^(−0.056·h) and P = 3.18·e^(−0.054·h), with P in
  mm/yr and h most likely in cm (the axis labels could not be extracted). Watersheds denude at 1–12 mm/yr, yet hillslopes
  below the treeline have "very little bedrock exposure". The authors expect the emergence of bare rock to be modulated
  largely by climate (rainfall and vegetation). They give no share law.
- **Gabet & Mudd 2010** (*JGR* 115, F04005, doi:10.1029/2009JF001526; read at source). A tree-throw and root-fracture
  model. A humped production function emerges and bedrock patches are transient. No share against E.
- **Milodowski, Mudd & Mitchard 2015** (*ESurf* 3, 483–499, doi:10.5194/esurf-3-483-2015; read at source). A
  roughness-based mapping method only. They find the transition gradual and patchy, with no functional form.
- **"Heimsath 2012 Critical zone"**: not found as a separate source with a share law. The relevant 2012 work is item 2.

### Verdict for a 16 m cell

**The best-suited published form is DiBiase et al. 2023 Eq. 4.** It is a linear ramp of the bare share in the
**mean hillslope angle** from S\* = 35° to S_c,rock. Its onset S\* = 35° is the game's tan 35° threshold. Neely 2019 makes
S_c,rock a rock-strength fact: 49–50° for densely fractured rock, 57° for sparsely fractured rock.

Two cautions for the bench:

1. **Scale.** The ramp's input is the mean slope over a hillslope (about 100 m long) or a catchment, not one cell's
   slope. A 16 m cell should read the mean over its hillslope neighbourhood.
2. **The game's own threshold.** If the 16 m ground is held at or under tan 35° (B97), the slope ramp is zero
   everywhere by construction. The share must then come from the erosion side.
   - On that side the only published mechanism is Heimsath 2012's stochastic landslide model: the derived
     f = 1 − exp(−(E − SPR)·T_soil/d̄).
   - It needs two missing laws: a soil regrowth time T_soil (published as a rough 1 000 yr) and a landslide depth d̄.
   - The alternative is the SGM data fit in item 1. That is a fit, not a law.

**The current "patchy band ends at E = 2·P0" is contradicted by every dataset read.**
- SGM soil cover survives on 30–50 % of hillslopes at E ≈ 13× the gentle SPmax.
- Heimsath's model keeps more than 80 % cover at 5× its SPR.
- New Zealand shows almost no bare rock at denudation rates far above its local soil production.

---

## 4. Parker, Wilcock, Paola, Dietrich & Pitlick 2007: bankfull geometry with gravity explicit, plus belt width

**Citation.** *JGR Earth Surface* 112, F04005. doi:10.1029/2006JF000549.

**Read.** At source (full paper).

**Dimensionless groups.**
- B̃ = g^(1/5)·B_bf / Q_bf^(2/5)
- H̃ = g^(1/5)·H_bf / Q_bf^(2/5)
- Q̂ = Q_bf / (√(g·D_s50)·D_s50²)

Q̂ contains no submerged specific gravity. The data's sediment was taken as quartz (2.65), or 2.63 measured for the
British set.

**Fits** (ordinary least squares; exponent uncertainties at 95 %):

| Eq. | Fit | Exponent ± 95 % | 95 % prediction interval |
|---|---|---|---|
| 10a | B̃ = 4.63·Q̂^0.0667 | ± 0.027 | factor 3.0 |
| 10b | H̃ = 0.382·Q̂^(−0.0004) | ± 0.027 | factor 3.0 |
| 10c | S = 0.101·Q̂^(−0.344) | ± 0.066 | factor 14.8 |

The authors replace 10b by the constant H̃ = 0.382 (their Eq. 11).

**Dimensional forms** (Eq. 12–14), g in m/s² and Q in m³/s:
- **H_bf = 0.382·g^(−1/5)·Q_bf^(2/5)**: confirmed.
- **B_bf = 4.63·g^(−1/5)·Q_bf^(2/5)·Q̂^0.0667**, which expands to B_bf = 4.63·g^(−0.2333)·Q_bf^0.4667·D_s50^(−0.1667).
- **S = 0.101·Q̂^(−0.344)**.

The extracted text lost the minus sign on g in Eq. 12–13. The sign above is the one dimensional analysis requires.

**Fitted range.** 72 reaches: Alberta 16, Britain 23, Idaho 23, Colorado 10.

| Quantity | Range |
|---|---|
| Q_bf | 2.7–5 440 m³/s |
| B_bf | 5.24–280 m |
| H_bf | 0.25–6.95 m |
| S | 0.00034–0.031 |
| D_s50 | 27–167.5 mm |

The relations cover single-thread alluvial gravel-bed rivers only. The authors warn against use outside the range. The
paper has no floodplain or meander-belt relation.

**Belt width: Williams 1986.** *Journal of Hydrology* 88, 147–164. doi:10.1016/0022-1694(86)90202-7.
- Meander belt width **B_m = 4.3·W^1.12**, with B_m and W (bankfull width) in metres. In feet the same law is
  B = 3.7·W^1.12, since 4.3 × 3.281^(−0.12) = 3.73. That is about 6 channel widths.
- Fitted on 153 rivers worldwide, with widths of 5–13 000 ft (about 1.5–4 000 m).
- Ward et al. 2002 give an envelope for setbacks, S_w = 6.92·W^1.12.

**Belt-width confidence.** **Secondary** (a Vermont DEC appendix and a Mission Creek setback report). The original paper
was not read. Williams' correlation coefficients are reported as mostly 0.95–0.99.

**16 m cell.**
- At D50 = 50 mm, B_bf reaches one 16 m cell at Q_bf ≈ 15 m³/s; smaller rivers are sub-cell.
- A cell lies in the river belt if its distance to the channel line is at most B_m/2.
- The game's discharge must first be converted to the bankfull (about 1.5-yr) flow. Parker 2007 does not give that
  ratio.
- The constants are calibrated on Earth's quartz-in-water.

---

## 5. Beven & Kirkby 1979: the topographic index, and its rank as static wetness

**Citations.**
- Beven, K. J. & Kirkby, M. J. (1979). A physically based, variable contributing area model of basin hydrology.
  *Hydrological Sciences Bulletin* 24(1), 43–69. doi:10.1080/02626667909491834.
- Beven, K. J., Kirkby, M. J., Freer, J. E. & Lamb, R. (2021). A history of TOPMODEL. *HESS* 25, 527–549.
  doi:10.5194/hess-25-527-2021.

**Read.** Secondary (Beven et al. 2021, by the original authors). The 1979 paper itself was not read.

**Definition.** λ_i = ln(a_i / tanβ_i), where:
- a is the **upslope contributing area per unit contour length** (m²/m = m);
- tanβ is the local surface slope.

**How the rank works.**
- Downslope flow is q = T₀·tanβ·exp(−D/m). D is the storage deficit; m is a depth parameter.
- A point is saturated when ln(a/tanβ) > D̄/m − λ̄, where λ̄ is the areal mean of ln(a/tanβ) over the catchment
  (2021 Eq. 7). When D̄ = 0, every point above the catchment mean is saturated.
- The catchment's baseflow is Q_b = A·e^(−λ̄)·e^(−D̄/m).
- The index is an **index of hydrological similarity**. The model computes only representative index values weighted by
  the catchment's **distribution function** of λ. So a cell's wetness order is its rank in that distribution, and the
  saturated share is the distribution's upper tail.
- Further method reference, not read here: Quinn, Beven & Lamb (1995), *Hydrological Processes* 9, 161–182,
  doi:10.1002/hyp.3360090204.

**16 m cell.**
- Take a = the tile's routed drainage area divided by the flow width (16 m for single-direction flow).
- The cell's static wetness is the percentile of λ among the cells of its own catchment.
- The node's runoff sets D̄, which sets the saturated share.
- tanβ = 0 on flats needs a stated rule (a floor is a numerical choice, to be justified).

---

## 6. Prentice et al. 1992, BIOME1: plant-type limits (Table 1) and dominance (Table 5)

**Citation.** Prentice, I. C., Cramer, W., Harrison, S. P., Leemans, R., Monserud, R. A. & Solomon, A. M. (1992). A
global biome model based on plant physiology and dominance, soil properties and climate. *Journal of Biogeography* 19,
117–134. doi:10.2307/2845499.

**Read.** **Secondary.** The paper was not reachable. The numbers come from the CRAN package **macroBiome 0.4.0**
(`sysdata.rda`: `bioPFTDefinitions` and `bioBiomeDefinitions`), whose documentation encodes "Table 1" and "Table 5 in
Prentice et al. (1992)". They match the commonly cited BIOME1 values.

**Variables.**
- Tc and Tw: mean temperature of the coldest and warmest month (°C).
- GDD5 and GDD0: annual growing degree-days above 5 °C and 0 °C (°C·day).
- α: the annual Priestley–Taylor coefficient, AET ÷ **equilibrium** evapotranspiration, from a soil-water bucket.

**Table 1** (blank = no limit; D = dominance class, 1 dominates):

| Plant type | D | Tc min | Tc max | GDD5 min | GDD0 min | Tw min | α min | α max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tropical evergreen tree | 1 | 15.5 | | | | | 0.80 | |
| Tropical raingreen tree | 1 | 15.5 | | | | | 0.45 | 0.95 |
| Warm-temperate evergreen tree | 2 | 5.0 | | | | | 0.65 | |
| Temperate summergreen tree | 3 | −15.0 | 15.5 | 1200 | | | 0.65 | |
| Cool-temperate conifer | 3 | −19.0 | 5.0 | 900 | | | 0.65 | |
| Boreal evergreen conifer | 3 | −35.0 | −2.0 | 350 | | | 0.75 | |
| Boreal summergreen tree | 3 | | 5.0 | 350 | | | 0.65 | |
| Sclerophyll / succulent | 4 | 5.0 | | | | | 0.28 | |
| Warm grass / shrub | 5 | | | | | 22 | 0.18 | |
| Cool grass / shrub | 6 | | | 500 | | | 0.33 | |
| Cold grass / shrub | 6 | | | | 100 | | 0.33 | |
| Hot desert shrub | 7 | | | | | 22 | | |
| Cold desert shrub | 8 | | | | 100 | | | |
| Polar desert | 9 | | | | | | | |

**Dominance rule (Table 5).**
1. Each plant type is present if all of its limits pass.
2. Only the present types of the lowest dominance number are kept.
3. Their combination names the biome.

| Biome | Kept plant types |
|---|---|
| Tropical rain forest | tropical evergreen |
| Tropical seasonal forest | tropical evergreen + raingreen |
| Tropical dry forest / savanna | tropical raingreen |
| Broad-leaved evergreen / warm mixed forest | warm-temperate evergreen |
| Temperate deciduous forest | temperate summergreen + cool conifer + boreal summergreen |
| Cool mixed forest | temperate summergreen + cool conifer + boreal evergreen + boreal summergreen |
| Cool conifer forest | cool conifer + boreal evergreen + boreal summergreen |
| Taiga | boreal evergreen + boreal summergreen |
| Cold mixed forest | cool conifer + boreal summergreen |
| Cold deciduous forest | boreal summergreen |
| Xerophytic woods / scrub | sclerophyll |
| Warm grass / shrub | warm grass |
| Cool grass / shrub | cool + cold grass |
| Tundra | cold grass |
| Hot desert | hot desert shrub |
| Semi-desert | cold desert shrub |
| Polar desert | polar desert |

That gives 17 biomes.

**Uncertain.**
- How the original handles class-3 combinations not listed above.
- The paper's exact daily interpolation for GDD and its bucket and soil-texture capacities.
- Whether the game's "PET ratio" is this α. α is AET over equilibrium evapotranspiration, so it can run up to about 1.26
  in principle, unlike AET/PET or P/PET.

**16 m cell.** The biome is a per-node climate fact. A cell can shift its α by its wetness rank (item 5) before the
limits are tested. That shift is a design choice to bench, not part of BIOME1.

---

## 7. Paulsen & Körner 2014: the treeline by the growing season

**Citation.** Paulsen, J. & Körner, C. (2014). A climate-based model to predict potential treeline position around the
globe. *Alpine Botany* 124, 1–12. doi:10.1007/s00035-014-0124-0.

**Read.** **Secondary:** the abstract via search excerpts and the GMBA treeline definition page. The full text was not
reachable (closed access).

**The model (TREELIM).** Confirmed from the abstract:
- The growing season is every day with a **daily mean temperature > 0.9 °C**.
- Trees need a season of at least **94 days**.
- The season's mean temperature must be at least **6.4 °C**.

**Fitted data.** 376 natural treelines identified on satellite images worldwide, matched to a climate database.

**Uncertain.** The source of the temperature and its corrections were not read: air temperature from gridded climate
with a lapse rate is likely, versus the root-zone measurements of Körner & Paulsen 2004 (46 sites).

**16 m cell.**
- From the node's annual mean temperature and seasonal swing, lapse-corrected to the cell's own height, build the daily
  means. Apply the two tests.
- A cell failing them is above the treeline: no tree cover there.

---

## 8. Klein, Randin & Körner 2015: forest height against P − PET

**Citation.** Klein, T., Randin, C. & Körner, C. (2015). Water availability predicts forest canopy height at the global
scale. ***Ecology Letters*** 18, 1311–1320. doi:10.1111/ele.12525. It is not in *Global Ecology and Biogeography*.

**Read.** At source (full paper).

**The headline relation.** The abstract gives H_mean (m) = 19.3 + 0.077·(P − PET), introduced as "roughly", and **does
not state the unit of P − PET**.
- With P − PET in mm/yr the relation gives impossible heights: about −135 m at −2 000 mm.
- So the coefficient must be per **cm**, i.e. 0.0077 m per mm.
- That matches Table 2's Eq. 7, whose linear term is 6.5×10⁻³ m/mm and whose intercept is 20.1 m.
- Confirm the unit before coding.

**The fitted polynomials** (Table 2, x = P − PET in mm/yr). Some minus signs were lost in extraction; the signs below are
the most likely reading.

| Eq. | Quantity | Fit | adj. R² |
|---|---|---|---:|
| 5 | Maximum height | H_max = −3.3e-14·x⁴ + 6.3e-10·x³ − 3.9e-6·x² + 6.3e-3·x + 44.4 | 0.89 |
| 6 | Absolute maximum (smoothed over 250 mm windows) | H_max\* = −5.4e-14·x⁴ + 9.4e-10·x³ − 4.9e-6·x² + 4.2e-3·x + 58.1 | 0.80 |
| 7 | Mean height | H_mean = 5.8e-14·x⁴ + 7.2e-10·x³ (sign?) 1.3e-6·x² + 6.5e-3·x + 20.1 | 0.92 |

**Shape and alternative.**
- Maximum height rises almost linearly from 6 m at x = −2 000 to 40 m at −1 000, then settles near 45 m above
  x = +500 mm.
- A Michaelis–Menten form with half-height at a shifted P − PET of 852 mm (x + 2 000) and a 69 m maximum fits about as
  well (R² 0.89).

**Data.** Canopy height from Simard et al. 2011 (GLAS lidar, 1 km). P − PET from CGIAR-CSI (Hargreaves PET, 1950–2000,
1 km). Forest cover from GlobCover 2009. P − PET spans −2 000 to about +3 000 mm/yr.

**16 m cell.** The node's P − PET gives the forest's mean and maximum canopy height. The 16 m cell takes them where it
is forested (below the treeline of item 7, inside a tree biome of item 6).

---

## 9. Lieth 1975: the Miami model of net primary production

**Citation.** Lieth, H. (1975). Modeling the primary productivity of the world. In Lieth, H. & Whittaker, R. H. (eds),
*Primary Productivity of the Biosphere*, Ecological Studies 14, Springer, pp. 237–263. Book doi:10.1007/978-3-642-80913-2;
the chapter doi is probably …\_12 (not verified).

**Read.** **Secondary:** Adams, White & Lenton (2004), *Ecological Modelling* 177, 353–391,
doi:10.1016/j.ecolmodel.2004.03.014, Appendix A.1 and its parameter table.

**Equations** (dry matter, g m⁻² yr⁻¹; T = annual mean air temperature in °C; P = annual precipitation in mm):
- NPP_T = 3000 / (1 + e^(1.315 − 0.119·T))
- NPP_P = 3000·(1 − e^(−0.000664·P))
- **NPP = min(NPP_T, NPP_P)**

Adams et al. multiply by 0.45 to express it in g C.

**Fitted data.** Not read (Lieth's original station set).

**16 m cell.** NPP is a per-node climate fact. It sets the density of the cover a cell can carry, with the cell's wetness
(item 5) modulating it if the bench chooses.

---

## What could not be read at source

| Source | What was read instead |
|---|---|
| The published ESPL 2012 text | The dissertation chapter (same paper, its Table 3.2) |
| Williams 1986 | Secondary restatements; metres vs feet reconciled |
| Beven & Kirkby 1979 | The authors' 2021 history |
| Prentice et al. 1992 | A CRAN implementation's encoded Table 1 and Table 5 |
| Paulsen & Körner 2014 | The abstract only |
| Lieth 1975 | Adams et al. 2004 |

**Unit open:** the unit of P − PET in Klein et al. 2015's headline linear relation.

**No published law found:** bare-rock share as a direct function of E or E/P0. Only data, a landslide-model mechanism, and
the slope ramp of item 3a exist.
