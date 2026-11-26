# Lichen on bare rock and on the tundra's ground (Tier 2) — sources (2026-11-25)

Read-only research building on `docs/investigation/2026-11-11/moss_lichen_sources.md` (its §4: "Tier 2 … needs a wet-day law";
its route (b), a named wet-day law from monthly rain). Nothing there is repeated. Marks: [S] read in the source, [2] second-hand
(an abstract, a search snippet, a later paper), [A] an inference or arithmetic here.

**Finding.** (1) No published law gives a month's wet days from its total: every weather generator takes the count as an INPUT,
and CRU's synthetic counts are anomalies about each station's observed normal. (2) The one macroclimate-to-activity law for
lichens (Raggio et al. 2017: linear in air humidity, temperature and light, rain saturating at ~40 mm a month) was read only as an
abstract (four European soil-crust sites, one year), and the game's land humidity is derived, `0.8 × wetness`
(`seasons/chain.rs`). (3) LiBry's cover closes analytically, no spin-up, once the year's growth rate is known; its spin-up is
the growth rate's hourly water budget. (4) The rock decides WHICH lichens and whether inside the stone, not the share. The
hydrated time is the owner's choice (§5).

## 1. Wet days from monthly totals: no closed law

- **The weather generators take the count as input.** WGEN (Richardson 1981) is fitted on daily records [2]. Geng et al. 1986:
  the transition probabilities are linear in the wet-day fraction `f_wet`, the gamma scale proportional to the mean rain per wet
  day [2, via Sommer & Kaplan]. Friend 1998 needs the "fraction of wet days" (parameters unpublished) [2]. LPJ-LMfire: monthly
  forcing "constrains total precipitation amount and number of wet days" (the counts are CRU's) [S].
- **GWGEN** (Sommer & Kaplan 2017, discussion version) [S]: `p11 = 0.2549 + 0.7451·f_wet` (R² 0.986), `p101 = 0.8463·f_wet`
  (0.968), `p001 = 0.7240·f_wet` (0.966); `θ = 1.268·p̄_d` (R² 0.879, `p̄_d` the mean rain on wet days). Fitted on 8 345
  GHCN-Daily stations, each calendar month pooled over the years (~50 million records). The month's number of wet days is an
  input, reproduced within ±1, so `p̄_d = P/N` needs `N`.
- **CRU** (New, Hulme & Jones 2000, J. Climate 13, eqs. 4–5) [S]: `WD = (a·PRE)^x`, `a = WD_n^(1/x)/PRE_n` (the station's
  1961–90 means), `x = 0.45` the least mean error over the CRU stations (station optima ~0.35–0.6); correlation with observed
  series 0.35–0.96, better in humid climates and frontal winters than in convective summers. It is an ANOMALY law about an
  observed normal, which is interpolated from 9 128 stations' counts (New et al. 2002) [S].
- **Frequency and intensity are separate fields.** Climate models overestimate the frequency of light rain (Sun et al. 2006) [2].
- **[A]** A lawful count would be a NEW climate law: the frequency of rain events. The live storm list counts mid-latitude
  systems, but the home planet is "calm by law" (B148), and convective rain days are not counted.

## 2. Hydrated (active) time: what is measured and modelled

| Lichen, place | Climate | Active share of the time | Mark |
|---|---|---|---|
| *Lecanora muralis* on rock, Würzburg | temperate | 35.6 % of the year (net photosynthesis 16.7 %, respiration 18.9 %); October 57.7 %, June 17.2 % | [2] Lange 2003 |
| *Diploschistes diacapsis*, El Cautivo | P 250 mm, MAT 18.5 °C | 16 % (LiBry fitted to 2013 fluorescence); dew on 78 % of nights, 24.8 mm/yr | [S] Baldauf et al. |
| *Umbilicaria aprina*, Botany Bay 77° S | cold desert | ~7 % over 28 months | [2] Schroeter et al. 2011 |
| Crusts, Hochtor 2 350 m / Garwood Valley | alpine / polar | continuously active in a 10-day summer series / rarely active | [2] Colesie et al. 2016 |

- **Raggio et al. 2017** [2]: monthly activity correlates linearly with light, air temperature and air relative humidity; the
  rain's effect is "saturating at about 40 mm per month"; humidity and temperature predict best. The constants are UNREAD
  (paywalled; the university's repository copy is restricted, HTTP 401).
- **Baldauf et al.** (LiBry) [S]: less rain alone left the cover unchanged; warming cut it through lower humidity and less dew.
  Rain saturates the thallus at once (`sat_max` 0.3); dew wets it slowly.
- **[A] The rain route's ceiling.** A wet thallus loses water at about the potential rate, so rain can keep it hydrated for at
  most `P_s/PET_s` of the time. Each event adds at most the thallus's water capacity, hence Raggio's saturation.
  - Readings (P and PET from memory): Würzburg ~0.9 against 0.36 measured; El Cautivo ~0.19 against 0.16 with the dew.
  - The ceiling is loose where it rains often and tight where it is dry. Dew and fog come on top.

## 3. From active time to growth and cover

- **Growth follows the light received while wet** (Palmqvist & Sundberg 2000) [2]: 0.2–1.1 g of dry matter per MJ of sunlight
  intercepted while wet, five Swedish macrolichens; ground lichens gained 30–70 g/m², epiphytes 1–4 (shorter wet periods). Much
  activity is dark: in Lange's *Lecanora* net photosynthesis takes under half of the active time [2].
- **LiBry's cover** [S: Porada 2013 eqs. B6, B8, §B2.3; Baldauf]: thallus area `A = min(x_Aspec·B, A_ground,max)`, growth
  proportional to the existing cover; a disturbance every `τ_veg` (tundra and desert 15 yr, boreal 100) resets the biomass, and
  the grid's mean is the time mean over one cycle. Baldauf uses a constant mortality instead: 900 years from 10 % to steady state.
- **On rock.** A rock exposed ~60 years in a Norwegian pine forest at 700 m is partly covered (Jettestuen et al. 2010 [S, a
  photo caption; the equations are images]). *Rhizocarpon geographicum*'s diameter grows 0.64 ± 0.24 mm a year in Iceland [2]
  (Bradwell & Armstrong 2007). Growth falls about a hundredfold from the Antarctic Peninsula to the Dry Valleys, correlated with
  the mean annual temperature [2] (Sancho et al. 2007, 2019; MDPI refused the download, HTTP 403). Armstrong [2]: 31 % of
  *Parmelia conspersa*'s lobes tracked the monthly rain or rain days, and growth rose with wettings up to ten; *R. geographicum*'s
  peaks came with > 300 mm or > 50 rain days a quarter, but with no linear correlation.
- **The tundra.** Macrolichen biomass falls as vascular biomass rises in sub- and mid-arctic sites, more steeply in milder
  climates, with no relation in the coldest (Cornelissen et al. 2001 [2]). Under 0–200 cm of snow, snow a little deeper than at
  home gave *Alectoria* and *Flavocetraria* negative growth (Bidussi et al. 2016 [2]). Readings, not a law: lichens hold
  69–136 g/m² in Yamal subzones B–D, where reindeer leave the mosses; crusts cover 20–67 % of subzone A (Walker et al. 2012
  [S]). Mat lichens are over 60 % of reindeer winter food, and trampling removes them (Crittenden 2000 [2]).

## 4. The rock

- **Flint against limestone** (Temina & Kidron 2015, Negev) [2]: the two get similar dew, but it lasts longer on flint. Flint
  carries surface lichens; limestone carries mostly ENDOLITHIC ones, living inside the stone, so the face looks bare or pitted.
- **Dew** (Kidron & Temina 2013) [2]: at ~100 mm of rain, dew of 0.11, 0.21 and 0.32 mm raised the lichens' surface growth and
  chlorophyll.
- **Water held by the rock** [2]: andesite held more water than limestone (Bryologist 2006), and basalt is more porous than
  chalk.
- **Communities** [2]: each rock has its own community (British Lichen Society).
- **[A]** No published law gives the covered share by rock. The rock sets which community grows, and so its colour (lime-loving
  or acid-loving); lichens inside the stone on dry carbonates; and how long a porous rock stays wet. The first two can be drawn
  from the held rock kind; the third has no law.

## 5. A closed share without spin-up [A]

- **The cycle mean.** Take LiBry's reset form with net growth `r` per year and initial cover `c0`. The cover `c0·e^(rt)` reaches
  the area `A` at `t_f = ln(A/c0)/r`. Averaged over a cycle `τ`: `c̄ = A·(1 − t_f/τ) + (A − c0)/(rτ)` if `t_f < τ`,
  `c̄ = c0·(e^(rτ) − 1)/(rτ)` otherwise, and no lichen if `r ≤ 0`.
- **The rock's cycle.** On rock, `τ` is the rock skin's age `L/E` (≥ 1 kyr; the earlier study §4).
- **The growth rate.** `r = x_Aspec·η·Q_wet − k_turn`, where `Q_wet` is the light received while hydrated. Only `Q_wet` is open.

**Recommended form [A].**
- **Rock (Tier 2a).** The lichen share of the bare-rock share `s_ρ` is `c̄(r, τ = L/E)/A`.
  - `Q_wet = Σ_s h_s·d·PPFD_s` over the active seasons (snow-free, air over 0 °C), where `d` is the lit share of the active time.
  - `h_s = min(1, P_s/PET_s)`. In rainy places its overshoot does not matter, because the rock fills anyway in a long `τ`.
  - So the share is decided at the dry and cold margins. There it falls smoothly with `r` and follows the climate's fields (B233).
  - Limestone draws its lichens inside the stone (the paired scans, the earlier study §7).
- **Tundra (Tier 2b).** ONE mat stays on unsaturated soil: vascular plants first (Cornelissen), cryptogams under `1 − f`. No law
  splits lichen from moss on the held fields: its controls (snow depth, grazing, fire) are not held.
- **Constants and their calibration bodies.** `η` = 0.2–1.1 g/MJ (Palmqvist & Sundberg's five Swedish macrolichens);
  `x_Aspec`, `k_turn`, `c0` from LiBry's ranges (Porada 2013, Tables B7–B13; READ AT SOURCE in §6); `τ_veg` from Porada
  2013 Table B3; `L` ~1 m (named); `d` ≈ 0.47 from Lange's *Lecanora* (net photosynthesis 16.7 % of the year over 35.6 % active) [A].
- **Missing.** The rain-event frequency. Dew, fog and night humidity, which dominate dry places: the held land humidity is
  0.8 × the wetness. Snow drift. Grazing and fire. A lichen–moss split law.
- **The owner's choice: the hydrated time.** (a) The `P/PET` ceiling: closed now, an upper bound, no dew. (b) Raggio's
  regression: the paper must be bought, and it would read the derived humidity. (c) A rain-event law in the climate chain: a
  generator change.

## 6. LiBry's parameters read at source (2026-11-25)

Read whole: Porada et al. 2013 (its Appendix B holds every equation and Tables B1–B16; the journal lists no separate supplement).
Beside it: Porada's thesis (MPI-BGC Tech. Rep. 32, 2014, ch. 3 = the 2014 GBC paper) and Porada, Ekici & Beer 2016 (TC 10) [S].

**The cover equations [S].**
- Ground area `A = min(A_baresoil, 1 − LAI/5.7)` (B6); thallus area `min(x_Aspec·s_B, A)` (B8); the cover `Φ_area` is that area (B9).
- Biomass `s_B += (f_growth − f_loss)·Δt` (B66), `f_loss = τ_B·s_B` (B57). Growth is 0.75 (`p_ηgrowth`) of the sugar allocated; the
  sugar is GPP less maintenance respiration (B52–B54, B58). Respiration `R_spec·s_B·Φ_act`, by Q10 (B51).
- GPP = min(light-limited, CO₂-limited)·`Φ_act` (B47–B49). The electrons `J = min(SW↓·(1−x_α)·e^(−0.5(LAI+SAI))·p_PAR·p_quant·w_CCM,e·Φ_area,
  J_max·s_B)` (B41): per AREA while the light limits, per BIOMASS once saturated.
- Disturbance (§B2.3): fire or treefall sets the biomass "back to the initial value" every `τ_veg`; herbivory does the same on the
  ground of savanna, grassland, desert and tundra. "If the averaging period is at least as long as one disturbance interval, the
  mean value is correct"; the output is the last 100 yr of 2 000. TC 2016 §2.1 restates it: the cover is periodically set "back to a
  small initial value … averaging over a whole disturbance cycle".

**The closed form [A], checked.** Uncapped, the cover is `x_Aspec·s_B` and every flux scales with `s_B`: `c = c0·e^(rt)`, `r` the
year-mean specific net growth. At `x_Aspec·s_B = A` only the AREA is capped (the biomass rises until the capped GPP pays respiration
and turnover; for `r > 0` the cover stays `A`). With `t_f = ln(A/c0)/r`:
- `t_f < τ`: `c̄/A = 1 − [ln(A/c0) − 1 + c0/A]/(rτ)`; otherwise `c̄ = c0·(e^(rτ) − 1)/(rτ)`. This is §5's form, rewritten.
- `r ≤ 0`: LiBry keeps only strategies with a positive biomass (§2.2), so §5's "no lichen" is LiBry's own filter. The cover then
  STEPS from `c0` to 0 along the `r = 0` contour. The edge follows a field (B233), but its height is `c0`, so a small `c0` hides it.
- `c0` enters only through `ln(A/c0)`. LiBry's later dynamic scheme (TC 2016 eqs. 1–4) is `dA/dt = η_E·G·A(1−A) − D·A`, with
  `η_E` 0.85 "selected to obtain a realistic global distribution" (A TUNED CONSTANT) and `D` 0.00083 a month (a 100-yr fire). Its
  steady state `1 − 1/(η_E·rτ)` equals the reset form at `c0/A ≈ 0.13` [A].

**The parameters [S]** (Porada 2013). Each strategy draws its parameters by a Latin hypercube (§B1). "exp" is log-uniform (B2), its
limits ½ of the lowest and 2× the highest literature value; "lin" widens the literature range by its mean-to-extreme distance (B1).

| Quantity | Value or range | Unit | Map, table |
|---|---|---|---|
| `x_Aspec` specific projected area | 0.3–240 (geometric mean 8.5; literature 0.6–120 [A]) | m² (kg C)⁻¹ | exp, B9, Fig. B2 |
| `τ_B` turnover (`k_turn`) | NOT drawn: `τ_B = w_loss,R·x_Rref`, `w_loss,R` = 54 771 (kg C) s (mol CO₂)⁻¹ yr⁻¹ (B10), set by the geometric means of 0.03–1.5 yr⁻¹ and `x_Rref`; the strategies span 0.0055–8.2 [A] | yr⁻¹ | B56, Fig. B15 |
| `x_Rref` respiration at 10 °C | 1×10⁻⁷–1.5×10⁻⁴ (Rubisco `= 3.6·x_Rref`, B38) | mol CO₂ (kg C)⁻¹ s⁻¹ | exp, B9 |
| `x_Θmax` water capacity | 1–160 | kg H₂O (kg C)⁻¹ | exp, B9 |
| `x_ΦΘ,sat`, `x_ΨH₂O` | 0.3–1; 5–25 | – | lin, B9 |
| `x_VCmax`; `x_VOmax` | 0.6–26.8 (exp); 0.1–2.5 (lin) | s⁻¹ | B9 |
| `x_Q10`; `x_Topt,PS`; `x_Ea,KC`; `x_Ea,KO` | 1–3; 278–313 K; 3×10⁴–1.3×10⁵; 5×10³–5.5×10⁴ J mol⁻¹ | | lin, B9 |
| `x_α` albedo; `x_alloc`; place; CCM | 0–1; 0–1; canopy or ground, 50 %; with or without, 50 % | – | B9 |
| `c0` initial biomass or cover | NOT GIVEN in any table ("the initial value"; TC 2016 "a small initial value") | | §B2.3 |
| `τ_veg`, stems & ground | tropical rainforest 100, tropical dry 32, tropical needleleaf 100⋆, temperate broadleaf 100, temperate evergreen 100⋆, boreal 100, savanna 5 (fire), grassland/desert/tundra 15 (herbivory), Mediterranean 50; on leaves 1.4–6.0 | yr | B3–B5 |
| Fixed | `p_PAR` 2.0699×10⁻⁶ mol J⁻¹, `p_quant` 0.5, `p_Ω` 18 K, `p_ηgrowth` 0.75 (B11); `w_CCM,e` 0.67, CO₂ diffusivity 0.14 → 5.7×10⁻⁴ mol m⁻² s⁻¹ as the thallus fills, shape 12 (B10, B19); no activity under > 0.1 m of snow (B8, §B4.5) | | |

**How the result aggregates [S].** 3 000 strategies run 2 000 yr hourly on T42 (WATCH 1958–2001); only survivors count. "Average"
gives every survivor equal weight (the lower bound, 0.34 Gt C/yr); "maximum" takes the fastest-growing one alone (the upper bound,
3.3). The cover maps are the average. Cover read (§3.1, Fig. 6a): deserts ~10 % or lower, (sub)polar ~30 %, forests 40–65 % (canopy
included). The ranges pool lichens AND bryophytes (Fig. B2 cites both); there is no lichen-only box.

**Activity and light, checked against `Q_wet`.**
- Water [S]. Uptake is `(rain + snowmelt)·φ_prec·Φ_area` (B59). Loss is `min(stored, E_pot)` by the thallus's own Penman–Monteith (B30,
  B60); a negative `E_pot` is DEW or FOG, already counted (§B4.3). Runoff starts past `x_Θmax·s_B` (B17, B61). `Φ_act = min(1,
  Φ_Θ/x_ΦΘ,sat)` (B21) scales GPP and respiration. The CO₂ diffusivity falls ~250× from dry to full (B19), so the yield peaks at a
  middle saturation (Fig. B12).
- [A] So `h_s = min(1, P_s/PET_s)` is LiBry's rain-only ceiling while no shower overflows the store (`x_Θmax/x_Aspec` ≈ 1.5 mm per m²
  of thallus at the geometric means). Dew and fog add to it; runoff and partial activity take from it. LiBry's PET is the thallus's
  own, not the climate's.
- LiBry has no `η` [A from B11, B41, B47]. Its gross yield `(1−x_α)·p_PAR·p_quant·(C−Γ*)/(4C+8Γ*)` is at most 0.26·(1−x_α) mol C per MJ
  of shortwave (3.1·(1−x_α) g C/MJ), of which 0.75 becomes biomass, before respiration. That is a GROSS ceiling; Palmqvist's 0.2–1.1 g
  DM/MJ is a NET field yield.
- ★ [A] The linear `x_Aspec·η·Q_wet` is only LiBry's light-limited branch. For the geometric-mean strategy `J_max·s_B` (at 15 °C:
  2.8 × 4.0 s⁻¹ × 1.4×10⁻⁵ mol Rubisco per kg C ≈ 1.6×10⁻⁴ mol e⁻ (kg C)⁻¹ s⁻¹) binds above ~25–35 W/m² of shortwave. In daylight
  its growth then goes by BIOMASS × active time, and `x_Aspec` enters only through the area cap and the water (a larger area dries
  faster: the paper's Fig. 4). Our form has no such trade-off, so `x_Aspec` must be one NAMED value: LiBry's box maximum would fill
  every rock.

**Rock [S].** The 2013 model has no rock surface. Ground lichens live on CLM's "bare soil", "not occupied by herbaceous vegetation …
highest in … deserts or mountain tops" (§B2.2); rock outcrops appear only in the introduction. The desert and tundra `τ_veg` of 15 yr
is HERBIVORY by herds, "estimated by best guess due to lack of data" (Table B5); fire and treefall are "–" there. It does not apply
to a rock face, so §5's `τ = L/E` stands. The thesis ch. 3 takes rock lichens' carbon as the ground's × the cell's rock-surface
fraction, with six rock classes for phosphorus only: no cover of its own.

**Still missing.** `c0` (the source code is "available on request"). A lichen-only or rock-only parameter box. A temperature limit:
2013 has no freezing of the thallus, so "air over 0 °C" is ours. A margin-growth law for crustose colonies: LiBry's cover grows
exponentially with its biomass. ONE strategy's choice: the box's geometric means, a named rock lichen, or LiBry's maximum run as an
optimisation over the box with the water trade-off kept.

## Sources

**[S].** New, Hulme & Jones 2000, J. Climate 13, 2217 (CEDA crupaper.pdf); New et al. 2002, Clim. Res. 21, 1. Sommer & Kaplan
2017, GMDD gmd-2017-42. Pfeiffer, Spessa & Kaplan 2013, GMD 6, 643. Porada et al. 2013, Biogeosciences 10, 6989. Baldauf,
Porada, Raggio, Maestre & Tietjen, bioRxiv 10.1101/2020.06.09.141564 (J. Ecol. 109, 1370). Walker et al. 2012, ERL 7, 015504.
Jettestuen et al. 2010, PLoS ONE 5, e12820 (XML). `crates/terrain/src/seasons/chain.rs`. §6: Porada 2014, MPI-BGC Tech. Rep. 32
(thesis); Porada, Ekici & Beer 2016, The Cryosphere 10, 2291; Porada et al. 2017, BG 14, 1593 (its §2 on the dynamic scheme).
**[2].** Geng, Penning de Vries & Supit 1986, Agric. For. Meteorol. 36, 363. Richardson 1981. Friend 1998, Ecol. Model. 109,
121. Sun, Solomon, Dai & Portmann 2006, J. Climate 19, 916. Raggio et al. 2017, Geoderma 306, 10. Lange 2003, Flora 198
(Part II). Schroeter et al. 2011, Polar Biol. 34, 13. Colesie et al. 2016, AAAR 48, 449. Palmqvist & Sundberg 2000, Plant
Cell Environ. 23, 1. Bradwell & Armstrong 2007, J. Quat. Sci. Armstrong 1973, 1976, 2006. Sancho, Green & Pintado 2007,
Flora 202, 667. Sancho et al. 2019, Diversity 11, 42. Cornelissen et al. 2001, J. Ecol. 89, 984. Bidussi, Solhaug & Gauslaa
2016, Lichenologist 48, 237. Crittenden 2000, Rangifer 20, 127. Temina & Kidron 2015. Kidron & Temina 2013. Bryologist 109,
348 (2006). British Lichen Society.
**URLs.** https://artefacts.ceda.ac.uk/badc_datadocs/cru/crupaper.pdf ·
https://crudata.uea.ac.uk/cru/data/hrg/tmc/new_et_al_10minute_climate_CR.pdf · https://gmd.copernicus.org/preprints/gmd-2017-42/ ·
https://gmd.copernicus.org/articles/6/643/2013/ · https://bg.copernicus.org/articles/10/6989/2013/ ·
https://www.biorxiv.org/content/10.1101/2020.06.09.141564 · https://www.geobotany.org/library/pubs/WalkerDA2012_erl_015504.pdf ·
https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0012820 · https://doi.org/10.1016/j.geoderma.2017.07.001 ·
https://doi.org/10.1016/0168-1923(86)90014-6 · https://www.image.ucar.edu/idag/Papers/Sun_etal_Rain.pdf ·
https://doi.org/10.1046/j.1365-3040.2000.00529.x · https://doi.org/10.1007/s00300-010-0851-7 · https://doi.org/10.1657/AAAR0015-047 ·
https://doi.org/10.1111/j.1365-2745.2001.00625.x · https://doi.org/10.1017/S0024282916000086 · https://doi.org/10.7557/2.20.2-3.1508 ·
https://doi.org/10.1016/j.flora.2007.05.005 · https://doi.org/10.3390/d11030042 · https://nora.nerc.ac.uk/id/eprint/2361/ ·
https://publications.aston.ac.uk/id/eprint/38468 · https://agris.fao.org/search/en/records/65df36636eef00c2cea2325a ·
https://bg.copernicus.org/articles/10/6989/2013/bg-10-6989-2013.pdf ·
https://db-thueringen.de/servlets/MCRFileNodeServlet/dbt_derivate_00037316/32_2014_TechnicalReport_Porada%20A.pdf ·
https://tc.copernicus.org/articles/10/2291/2016/ · https://bg.copernicus.org/articles/14/1593/2017/
