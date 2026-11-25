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
  `x_Aspec`, `k_turn`, `c0` from LiBry's ranges (Porada 2013, Tables B7–B13; to read before any build); `τ_veg` from Porada
  2013 Table B3; `L` ~1 m (named); `d` ≈ 0.47 from Lange's *Lecanora* (net photosynthesis 16.7 % of the year over 35.6 % active) [A].
- **Missing.** The rain-event frequency. Dew, fog and night humidity, which dominate dry places: the held land humidity is
  0.8 × the wetness. Snow drift. Grazing and fire. A lichen–moss split law.
- **The owner's choice: the hydrated time.** (a) The `P/PET` ceiling: closed now, an upper bound, no dew. (b) Raggio's
  regression: the paper must be bought, and it would read the derived humidity. (c) A rain-event law in the climate chain: a
  generator change.

## Sources

**[S].** New, Hulme & Jones 2000, J. Climate 13, 2217 (CEDA crupaper.pdf); New et al. 2002, Clim. Res. 21, 1. Sommer & Kaplan
2017, GMDD gmd-2017-42. Pfeiffer, Spessa & Kaplan 2013, GMD 6, 643. Porada et al. 2013, Biogeosciences 10, 6989. Baldauf,
Porada, Raggio, Maestre & Tietjen, bioRxiv 10.1101/2020.06.09.141564 (J. Ecol. 109, 1370). Walker et al. 2012, ERL 7, 015504.
Jettestuen et al. 2010, PLoS ONE 5, e12820 (XML). `crates/terrain/src/seasons/chain.rs`.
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
https://publications.aston.ac.uk/id/eprint/38468 · https://agris.fao.org/search/en/records/65df36636eef00c2cea2325a
