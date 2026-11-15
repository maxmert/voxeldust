# The meadow's forbs and flowers: where and when, by law? (B230 (3)): a sources study

Read-only study, 2026-11-11. No code was changed, built or run. It answers B230 (3), *"Research a law now"*, for the meadow's
forbs and flowers. It was written against B220–B231, the ground-kinds study (`docs/investigation/2026-11-11/ground_kinds_by_law.md`
G12/Q6), the surface design (`docs/investigation/2026-11-02/surface_design.md` S7, §3.4, §4.3), `crates/terrain/src/substance.rs`
(`LifeForm`, `PLANT_TYPES`, `PlantClimate`, `fapar_max`, `WetClimate`), `crates/terrain/src/soil.rs` and the climate record
(`sea_wind.rs`: 16 seasons, `SEASONS_SHIFT` 4, each season's air, sunlight, rain and PET shares per climate cell).

**Marks.** [S] read at source here (full text, or the asset record). [2] second-hand (an abstract, a summary, or a later paper
quoting it). [M] from memory, to be read before anything is built. ARITH a sum done here. EST an estimate.

**Revised after B234** (the owner: "Accept": no flowers drawn now; the bloom season benched as maps; a first-hand reading;
flowers later as plant models). The marks below are the reading's. §8 says what the sources actually say, §9 gives the bench's
maps and numbers. **The verdict stands, now on first-hand numbers: the three factors do NOT close on held fields.**

---

## 0. In one page

1. **The verdict, plainly: no law is good enough yet to draw flowers.**
   - The drawn share of petals is a product of three factors. Only the middle one has a law:
     `p_flower(node, season) = φ (forb share of the cover) × b(season) (share of the forbs in bloom) × δ (petal area per forb cover)`.
   - **φ, the forb share: no law.** Every published relation is either species richness, not cover (Grime's hump, Borer 2014),
     or it needs grazing, mowing, fire or nitrogen, which the game does not model (§2). Read at source: NutNet's 94 sites find the
     forb share of cover UNRELATED to aridity (PET: −0.00, p 0.98) and cut by nitrogen (−7 %). Paruelo & Lauenroth 1996 model
     shrubs and C3 and C4 grasses only, no forbs (§8).
   - **b, the bloom season: a partial law.** Thermal time (degree-days over a base, Réaumur's law) times the water season. It runs on
     fields the game already holds on both hosts. But the community's bloom curve needs an Earth species pool's spread of thermal
     constants. That spread runs from 20 to 1 900 degree-days in the one table read (§3).
   - **δ, the petal cover: no law.** It is defined (Fang 2016's flower fraction) and it is measured site by site (UAV and
     quadrats). No study read gives a general relation. One measured meadow reading at first hand: three subalpine meadows in Utah
     over the bloom (7 July, 6 and 20 August) averaged **0.9–1.2 % of the ground in flower by drone** (2.4–4.8 % by eye, which
     over-reads 2–5 times; Anderson et al. 2024). A yellow oilseed-rape CROP reaches 35 % (Fang 2016) (§4, §8).
2. **Where flowers belong naturally.** On Earth the flower-filled "meadow" picture is mostly the HAY MEADOW, a semi-natural sward
   kept by mowing [M]. The game models no mowing and no grazing, so that picture has no lawful place. Natural forb-rich, flowering
   grasslands stand in three places [M]:
   - the alpine and subalpine meadows past the tree line (`Tundra`, cold `Grass`; their bloom set by snowmelt and heat sum, Molau
     2005 [2], CaraDonna 2014 [S]);
   - the steppe and prairie in their wet season (`Grass`);
   - wet ground (B221's saturated cells).
   Desert and Mediterranean annual blooms follow single rain events (Beatley 1974 [2]), which the season record cannot see.
3. **What can be done now without breaking a rule:** a BENCH READING of the bloom WINDOW (the thermal season by degree-days, the
   water season by B221's bucket) as maps. It draws no flowers. The same window gives the grass's green and dormant season look,
   which the ground-kinds study (R8, G11, Q9) owes anyway. DONE on the home planet (B234): §9.
4. **Textures.**
   - No top-down flowering-meadow ground scan exists in Poly Haven, ambientCG or CGAxis (records read [S], §5).
   - CC0 flowering forbs exist as 3-D PLANTS (Poly Haven: dandelion, celandine, seven Karoo wildflowers).
   - Bought 3-D plants exist at CGAxis (grass with clover and daisies, cornflowers, yarrow).
   - Flowers fit the vegetation assets (B178 Q6) better than a ground layer. The petals' law colour can come from measured petal
     spectra (FReD, Arnold et al. 2010 [2]).
5. **The price of waiting.** Nothing crosses a realm boundary in any option here, and nothing moves the world. Leaving the flowers
   OUT keeps today's `plant_grass` drawing (`Grass004`/`Grass001`).

## 1. The fields the game holds (both hosts), and what each candidate law would read

| Field | Scale | Where | Read by |
|---|---|---|---|
| Life form (BIOME1: Grass, Tundra, Scrub …), α, GDD₀, GDD₅, Tc, Tw | node | `substance.rs` `PlantClimate`, `life_form` | where a grassland stands |
| Green share `f` (Cai et al. 2025, the year's greatest) | node | `fapar_max` | the sward's light (Beer, `k` 0.5) |
| Each season's air (anomaly about the cell's mean), sunlight, humidity | climate cell × 16 seasons | record v11+ (`season_t_k`, `season_sun_w_m2`) | thermal time per season |
| Each season's rain and PET shares | climate cell × 16 seasons | record v12 (`season_rain_share`, `season_pet_share`), `WetClimate` | the water season (Manabe's bucket, B221) |
| Soil depth, bare rock, the river's ground | 16 m cell | `soil.rs` (Heimsath/Roering, Oregon) | the soil-mantled share |
| Saturated share by season | 16 m cell | `wet.rs` (B221) | wet meadows |
| Day length | node × season | derivable from the almanac (declination, latitude); no function today | photoperiod |
| Single rain events, mowing, grazing, fire, nitrogen | — | NOT HELD (the storm list holds no rain event sizes; no land use) | the laws of §2 and Beatley's trigger |

## 2. Part 1: the forb share of a grassland's cover (φ)

| Candidate | What it says | Form / fit | On held fields? | Mark | Verdict |
|---|---|---|---|---|---|
| Grime's humped-back model (Grime 1973; Al-Mufti et al. 1977, J. Ecol. 65, 759) | species RICHNESS peaks at intermediate standing crop plus litter | a hump, fitted on 0.25 m² quadrats in Sheffield | biomass from `f`/Miami, yes | [2] | richness, not the forbs' cover. Fraser et al. 2015 (Science) found the hump worldwide [M] |
| Light competition (Newman 1973 [M]; Hautier et al. 2009 Science [M]; Borer et al. 2014 Nature 508, 517 [2]) | nutrients cut diversity through light at the ground; herbivores restore it | experiments, 40 sites (Borer) | ground light `1 − f`, yes; nutrients and herbivores, no | [2]/[M] | mechanism only; no forb-share law |
| NutNet (Nelson et al. 2025, Commun. Biol. 8, PMC11910660; 94 sites, 6 continents) | the FORB SHARE OF COVER (forb cover over total cover) falls 13 % under NPK and micronutrients and 7 % under nitrogen alone; herbivores offset that only at high intensity; **its relation to aridity (PET) is nil, −0.00 (−0.15…0.15), p 0.98**; aridity lowers forb RICHNESS, not cover | factorial experiment | nutrients and herbivores, no; PET, yes, and it does not predict | [S] | the one global test of φ against a held climate field: no relation |
| Resource ratio, R* (Tilman 1982/1988 [M]) | grasses win on poor N by a lower R* | species parameters, N supply | no (no nitrogen field) | [M] | not drivable |
| CSR strategies (Grime 1977 [2]; Pierce et al. 2017's StrateFy [M]) | strategy per species from leaf traits | classification | no | [2]/[M] | gives a species' strategy, not a cover share |
| Paruelo & Lauenroth 1996 (Ecol. Appl. 6, 1212), North American grass and shrublands | climate explains shrubs (62 %, MAP and the winter share), C3 grass r² 0.37 (MAT, winter share), C4 grass. Its functional types are shrubs, C3 and C4 grasses only (Alcaraz-Segura et al. 2006 and Epstein et al. 2002 read it so) | regressions on MAT, MAP, seasonality | yes | [2] (no open full text found; ESA/Wiley) | NO FORB ROW: not a forb law |
| Annual dominance (DeMalach et al. 2026, arXiv 2607.08251, DRAGNet, 37 sites) | without disturbance annuals dominate only under very hot, dry summers; disturbance (removal and shallow tillage) raised annuals' relative cover 9 → 29 % and DOUBLED the climate space where annuals dominate; in forbs, annual cover expands | a climate-space fit | climate yes; disturbance no | abstract read at source (arXiv); the fit's numbers not read | a fit, not a law. Annual forbs need disturbance |
| Inner Mongolia snow fences (Liu et al. 2018), MAP 225–375 mm | the grass:forb ratio rose with snow depth at the dry sites only | experiment | partly | [2] | regional |
| Hydrological niches (Silvertown et al. 1999, Nature) | meadow species segregate along waterlogging and drying sums | niche axes | wetness, yes | [M] | which wet or dry forbs, not how many |
| Grazing and fire models (Milchunas, Sala & Lauenroth 1988 [M]; Collins et al. 1998 Science [M]) | forbs follow grazing history and fire frequency | conceptual / experiments | no | [M] | OUT until grazing and fire laws exist |

**Finding.** No published law gives φ from climate, soil depth, wetness or productivity alone. The productivity and light route
(φ falls as the sward closes) is a MECHANISM. Writing it as `φ ∝ 1 − f` (Beer at the ground) would be an inference, the same
kind as the ground-kinds study's G10 for herbs. It needs the owner's word, and no source fixes its constant.

## 3. Part 2: the flowering season (b)

| Law / reading | Form | Constants (body) | Mark | Held? |
|---|---|---|---|---|
| Thermal time (the spring-warming model; Réaumur 1735 [M]) | flowering when `Σ_days max(T − T_b, 0)` from a start date `t₀` reaches the species' thermal constant `F*` | `T_b`, `t₀`, `F*` per species | [M] law; [2]/[S] values | T: yes (PlantClimate's seasons; N1's daily spread) |
| Last & Roberts 2012 (Sibbaldia 10, RBGE), 120 garden species, Edinburgh 1978–2007 | `T_b` from −0.5 to +9.5 °C; degree-days counted from 1 JANUARY. The −0.5…+0.4 °C cohort (the largest, ~45 species) first flowers from 85 dd (*Crocus vernus*) to 1 900 dd (*Buddleja davidii*); its meadow and woodland herbs among them: *Lamium galeobdolon* 670, *Myosotis arvensis* 840, *Dactylorhiza majalis* 1 100, *Iris pseudacorus* 1 400, *Leucanthemum × superbum* 1 600; the +0.5…+1.4 °C cohort holds *Fritillaria meleagris* 180, *Pulsatilla vulgaris* 230, *Centaurea cyanus* 500. Across all species 20 dd (*Polygonatum*, `T_b` +7.5…8.4) to 1 900 dd | garden plants, not a meadow | [S] (Table 4 read) | — |
| Rauschkolb et al. 2025 (Funct. Ecol., 87 wild herbaceous species, six European gardens) | degree-days beat the null model for 70 % of species' flowering onset; `T_b ≈ 4 °C` best for most; later species need a later `t₀` | Europe | [2] abstract | — |
| CaraDonna, Iler & Inouye 2014 (PNAS 111, 4916), 121 subalpine species, 39 yr | the community's bloom is BIMODAL (two peaks almost every year). The season lengthened 34.7 d over the record. Temperature and snowmelt explain on average 66 % and 68 % of species' year-to-year flowering. No degree-days are reported | Rocky Mountains | [S] (PMC) | snowmelt: the snow law is not built (surface L3) |
| Molau, Nordenhäll & Eriksen 2005 (Am. J. Bot. 92, 422), 144 species, Swedish Lapland | snowbeds flower by snowmelt time, other ground by heat sum | subarctic-alpine | [2] | as above |
| Growing season index (Jolly, Nemani & Running 2005, GCB 11, 619) | GREEN-UP (leaves, not flowers) = `iTmin × iVPD × iPhoto`, each a ramp, the daily index's 21-day mean; r > 0.8 against NDVI at nine sites | TMIN −2…5 °C, VPD 900…4 100 Pa, day 10…11 h | [2] (constants as Xin et al. 2018, Agric. For. Meteorol., quote them; Jolly's own text not open) | Tmin via the day's cycle, VPD via humidity, day length via the almanac: derivable |
| Photoperiodism (Garner & Allard 1920 [M]; Körner & Basler 2010 [2] via Last & Roberts) | long-day and short-day plants flower past a critical day length | per species | [M] | day length derivable |
| Desert annuals (Beatley 1974, Mojave) | germination of winter annuals needs a > 25 mm rain event between late September and mid-December ("critical autumn rain"); 20–25 mm is the common minimum; but in 1991 most annuals of the western Mojave flowered after almost no autumn rain, on 67 mm in late February–March | Mojave | [2] (as Jennings 2001, Madroño 48, 162, read at source, states it) | NO: a single storm's size is not held |
| Bloom tempo (Szigeti et al. 2016, Ann. Soc. Entomol. Fr. 52, 289) | flower abundance changed ~6 % a day about the peak. **Trap:** its "6.3 ± 3.6 % cover" is the SAMPLING coverage, not flower cover | one meadow, Hungary | [2] | a reading |

**How it would run in the game.**
- Each node's season `s` of 16 has its own air `T_s` (the row's mean plus the cell's anomaly, as `plant_climate` reads it). It lasts
  `year/16` days, 22.8 d on Earth (ARITH), and N1's daily spread applies inside it.
- The thermal time from the end of a dormant season is `G(s) = Σ_{k≤s} d·max(T_k − T_b, 0)`. The water season is FAO's
  `P ≥ ½·PET`, extended by B221's bucket (the ground evaporating at least half its potential).
- The WINDOW is the green seasons where `G` crosses the cohort's thresholds. That much is lawful, and it is benched in §9.
  Two starts were refused on the maps there (B233): the coldest season and the hemisphere's winter solstice.
- The bloom INSIDE the window is not. It needs the pool's distribution of `F*` and each species' bloom length. The one table read
  spans 20–1 900 dd, a garden flora, not a meadow's. CaraDonna's community is bimodal, so no single curve is stated.
- A named Earth pool (PEP725 or a flora's thermal constants, read at source) could stand as a calibration. That is the open
  research item (Q3).

**Example (ARITH, Edinburgh-like seasons, T_b 0 °C).** With monthly means of about 4, 4, 6, 8, 11, 13, 15, 14 °C from January:
- the sums are ~120, 240, 420, 660, 1 000, 1 390 and 1 850 dd at the ends of January to July;
- so the upper ends of Last & Roberts's cohort ladder land in the months measured (910 dd late May, 1 400 dd end of June,
  1 850 dd end of July); the lower ends fall earlier, because each species' start date `K` differs (not read per species);
- a flora spread over that ladder flowers in EVERY warm season. "When" is a band of several of the 16 seasons, and how many
  flowers show at once is the unknown.

## 4. Part 3: the flowers seen from above (δ, and the colour)

| Source | What it measured | Values read | Mark |
|---|---|---|---|
| Fang et al. 2016 (Remote Sens. 8, 416), oilseed rape, UAV | defines the FLOWER FRACTION FF = the flowers' vertical projection over the ground area; 180 samples with FF 0–35 %; 550 nm reflectance estimates FF (R² > 0.6), RMSE < 6 %; no relation when soil shows | a yellow crop, not a meadow | [S] |
| Chen, Shen, Zhu & Tang 2009 (Ecol. Indic. 9, 818), Tibetan alpine meadow, *Halerpestes tricuspis* (yellow, July) | the hyperspectral flower index estimates flower cover; detectable from 0.066 when soil is under 50 %, better above 0.10 | thresholds only | [2] |
| Shen et al. 2009 (Can. J. Remote Sens. 35, 99); Shen et al. 2010 (IJRS 31, 2139) | yellow flowers lowered NDVI and EVI, MODIS included, at that site: a dense bloom shows at 250–500 m pixels | no cover range read | [2] |
| Kühsel & Blüthgen 2015 (Nat. Commun. 6, 7989), 40 German grasslands | flower cover = Σ units × each unit's display area (a circle from the diameter; a rectangle for zygomorphic flowers); Asteraceae ~10 → > 50 % of the flower cover with land-use intensity, Fabaceae 40 → 10 % | no absolute cover in the text | [S] (PMC) |
| Hicks et al. 2016 (PLoS ONE 11, e0158117), sown urban meadows, UK | flower COUNTS: peak single quadrat 34 143 flowers/m² (*Daucus carota* florets), season means per species | counts, no area | [S] (PMC) |
| Anderson et al. 2024 (Land 13, 99), three subalpine meadows, Sanpete County, Utah; flights at 10 m on 7 July, 6 August, 20 August 2019 | drone classes (blue, yellow, white flowers) 74–100 % accurate; MEAN FLORAL COVER over the quadrats 1.21 % by drone against 2.40 % by eye, over the macroplots 0.9 % against 4.81 %; by colour (drone, quadrats) blue 0.42, white 0.27, yellow 0.52 %; the eye over-reads 2–5 times | one region's meadows, the season's mean | [S] |
| FReD (Arnold et al. 2010, PLoS ONE 5, e14287) | petal reflectance spectra, > 2 000 records worldwide | the petals' law colours | [2] |
| Flower colour by latitude and elevation (Dalrymple et al. 2020, New Phytol.) | macroecological patterns in flower colour | — | [M] |

**Finding.**
- Petal cover is measurable (FF), and it can be large enough to change a meadow's colour at MODIS scale where one yellow species
  dominates.
- But no study read gives a general δ, or a distribution of peak flower cover across meadows.
- Order of magnitude only (EST, [M] sizes): a 4 cm daisy head (~13 cm²) at 100 heads/m² covers ~13 % of the ground. Real meadows
  range from ~0 to tens of percent. A number picked there would be a knob, which the owner's rules forbid.

**If a law comes, how it would draw.**
- The flowers are the TOP layer of the grass class, a node × season fact like the litter's composition. So it folds exactly between
  rungs (B227) and belongs to the surface design's SEASONAL LOOK (§3.4), evaluated in the shader from the per-cell season buffer.
  Nothing crosses, because both hosts read the season record.
- B218's coverage-kept height blend puts a flower layer's share on the highest quantiles of its scan's height. Flowers stand above
  the sward, so that fits the physics.

## 5. The textures and assets (CC0 first, bought otherwise; B178 Q7)

Each candidate was checked online today: Poly Haven API [S], ambientCG API [S], CGAxis records [S].

| Need | Poly Haven (CC0) | ambientCG (CC0) | CGAxis (licence) | Gap |
|---|---|---|---|---|
| Flowering meadow, top-down ground scan, 1–3 m, one kind, height map | none. `flower_scattered_dirt`/`_gravel`/`_asphalt` and `yellow_flower_mulch` are fallen petals on dirt, gravel or mulch. `leafy_grass` (2 m) is grass with leaves and twigs | none (`Grass001`–`008` are lawns; `Grass007` "lawn, moss, weeds") | none among 1 055 grass and 770 meadow matches (grass with stones, leaves, mud or snow) | **BUY elsewhere if a law comes** (Poliigon or textures.com not checked; Megascans not held, B177) |
| Flowering forbs as 3-D plants (the vegetation assets, B178 Q6) | `dandelion_01`, `celandine_01`, `periwinkle_plant`, `shrub_01` (*Ageratina*, flowering), `shrub_sorrel_01`; the Karoo set `flower_empodium`, `flower_gazania`, `flower_heliophila`, `flower_stinkkruid`, `flower_ursinia`, `leipoldtia_schultzei` (a desert bloom) | `FlowerSet001` (daisies, white and yellow; its form unchecked) | *Grass with Clover and Daisies* 60493/60500 (Ø 1 m, 2017); *Grass with Cornflowers* 60528/60536/60543; *Grass with Sow-thistles* 60391–60412; *Daisies* 60568; *Meadow Plant (Yarrow)* 2067247 (2021, 21.7 k triangles); *Meadow Plant (Clover)* 2067059 | none for the near view |
| Petal law colours | — | — | — | FReD spectra (§4), folded like the other law colours (D-TERRAIN-16) |
| Dormant or dry grass (the window's off-season) | `withered_grass` (2 m), `grass_ground` (dry, 2.5 m, already the desert kind) | — | — | none |

## 6. Risks

- **R1. Hay meadows are land use.** Drawing "flowering meadows" wherever BIOME1 says grass would draw a farmed landscape on an
  unfarmed planet (B23, SL5's one lawful world). The lawful flowering places are the three of §0 item 2.
- **R2. The pool's spread is a calibration of a flora,** not of a body. Any `F*` distribution must be named with its source flora,
  as B176 Q2 allows for Earth's plants. A garden flora (Last & Roberts) is the wrong body for a meadow.
- **R3. Snowmelt drives alpine bloom** (CaraDonna, Molau). The snow law (surface L3) is not built, so the alpine window would read
  air alone until it is.
- **R4. Season resolution.** 16 seasons of 22.8 Earth days cannot carry a bloom that turns ~6 % a day (Szigeti [2]). The window is
  lawful at that grain; a peak's shape is not.
- **R5. Second-hand values.** Every number in §2 and §4 except the [S] rows must be read at source before anything is built.

## 7. Questions for the owner (each with a recommendation)

**Q1–Q3 and Q7 RULED (B234, "Accept"): no flowers drawn now; Q2 benched (§9); Q3 read (§8); flowers later as plant models.**

- **Q1. Accept that no law is good enough yet for the flowers' SHARE (φ, δ)?**
  - Flowers stay OUT of the drawing, as B178 Q9 and the ground-kinds study's Q6 recommended.
  - **Recommend yes.** No stand-in share and no picked percentage: either would be a knob.
- **Q2. Bench the bloom WINDOW as a reading now?**
  - Maps on the three bodies: thermal time per season (`T_b` 4 °C per Rauschkolb, as a stated reading) × the water season
    (B221's bucket).
  - Nothing drawn, nothing crossing, no world change.
  - **Recommend yes (~1 day EST).** It also gives the grass's green and dormant season look that ground-kinds Q9/R8 owes. The moon
    and the desert world read none, as B221's wet law does.
- **Q3. A second read-only study, at first hand, before any buy?**
  - Read: Paruelo & Lauenroth 1996's forb row; Rauschkolb 2025's `T_b`/`t₀` table; a meadow flora's thermal constants (PEP725 or
    a community study); Anderson 2024's and other UAV studies' measured flower cover; Jolly 2005's constants.
  - It would test whether φ × b × δ closes on held fields.
  - **Recommend yes (~1–2 days EST).** If it does not close, flowers wait for the vegetation assets.
- **Q4. Photoperiod as a gate?**
  - Critical day lengths are per species. A community gate would be an inference.
  - **Recommend OUT for flowering.** Use day length only inside GSI's green-up law, if Q2's look needs it.
- **Q5. Desert and Mediterranean annual blooms** (Beatley's ≥ 25 mm in one rain)?
  - **Recommend OUT** until the storm list holds rain events (the weather step). Seasonal totals cannot stand in for one storm's
    size.
- **Q6. Where, when a law exists?**
  - **Recommend:** only alpine and subalpine ground past the tree line, the `Grass` forms in their wet season, and saturated cells.
  - Never a hay-meadow look over all grassland (R1).
- **Q7. Textures and assets.**
  - (a) Buy a top-down flowering-meadow scan elsewhere.
  - (b) Draw flowers as plant assets with the vegetation step (Poly Haven's CC0 forbs, CGAxis meadow plants), the far colour from
    the same law's share × FReD's petal colours.
  - **Recommend (b), and do not buy now.** The flowering meadow stays on the buy list only for the day a share law exists.

## 8. The first-hand reading (B234): what the sources actually say

| Source | Read how | What it says, that changes or confirms the study |
|---|---|---|
| Nelson et al. 2025 (NutNet, 94 sites) | [S] full text, PMC11910660 | φ is the forb share of cover. It is NOT predicted by aridity (PET −0.00, p 0.98). Nitrogen lowers it 7 %, NPKμ 13 %. Herbivores restore it only at high intensity. Neither driver is a held field |
| Paruelo & Lauenroth 1996 | [2]; no open full text (ESA/Wiley) | its functional types are shrubs and C3 and C4 grasses: there is NO forb regression to adopt |
| DeMalach et al. 2026 (DRAGNet, 37 sites) | abstract at source (arXiv) | disturbance DOUBLES (not triples, as first summarised) the climate space where annuals dominate. Forbs expand as annuals only under disturbance |
| Anderson et al. 2024 | [S] full text (PDF decoded) | the season's mean floral cover in three subalpine meadows is 0.9–1.2 % by drone and 2.4–4.8 % by eye |
| Fang et al. 2016 | [S] full text | FF definition; 0–35 % in a yellow crop |
| Last & Roberts 2012 | [S] Table 4 | degree-days from 1 January, by cohort. The 0 °C cohort runs 85–1 900 dd and holds meadow herbs |
| Rauschkolb et al. 2025 | [2]; full text closed (Wiley 403) | only the abstract's "`T_b` ≈ 4 °C for most species"; the fitted `t₀` and degree-day sums not read |
| CaraDonna et al. 2014 | [S] | the community's bloom is bimodal; no degree-days |
| Jolly et al. 2005 (GSI) | [2] via Xin et al. 2018 [S] | TMIN −2…5 °C, VPD 900…4 100 Pa, day 10…11 h, the 21-day mean: green-up, not bloom |
| FAO AEZ guidelines (Soils Bull. 73, ch. 2) | [S] the chapter page | `P ≥ ½·ET` starts and ends the growing period; "soil moisture storage must be considered" (its 100 mm and 5 °C are on other FAO pages, [2]) |
| Beatley 1974 | [2] via Jennings 2001 [S] | > 25 mm between late September and mid-December, and a counter-example (1991) |
| Szigeti 2016; Chen 2009; Shen 2009/2010; Molau 2005 | [2] (PDF did not decode; paywalled) | unchanged |

**Do the three factors close on held fields? NO.**
- **φ** has no law. The one global test against a held field (aridity) finds no relation. Its measured drivers (nitrogen,
  herbivores, disturbance) are not held.
- **b** closes only as a WINDOW: the seasons in which a published cohort's first-flowering thresholds fall while the grass is
  green (§9). The bloom's intensity inside the window needs a meadow flora's thresholds and bloom lengths. The one table read is a
  garden's, and CaraDonna's community is bimodal.
- **δ** is one region's reading, ~1 % of the ground over the bloom by drone. Nothing ties it to climate or soil.

**What ~1 % means for the drawing (EST, [M] albedos).** A yellow bloom (linear red ~0.6) on 1 % of a green sward (red ~0.05)
moves a far pixel's red from ~63 to ~66 sRGB levels: about three display levels, near W16's one-level line. So the flowers are
mainly a NEAR-EYE element, which fits B234's "flowers later as plant models".

## 9. The bench: the bloom season as maps on the home planet (B234)

**The bench.** `crates/bins/examples/bloom_bench.rs`. It reads the stored artifact and the stored climate record through a
copy-on-write clone of the home planet's store file, with the cluster down; the clone is deleted after. Nothing is written,
nothing crosses, the world does not move.
- Maps: `VD_REALM_STORE=<clone> cargo run --release -p vd-bins --example bloom_bench -- OUT_DIR home [MAP_W] [CORES]`.
  It took 12.3 min on 6 threads with the machine at load ~18, and 1.46 GB at its peak.
- A transect, node by node: `… bloom_bench -- OUT_DIR probe probe LAT LON0 LON1`.

**The rules.**
- Thermal time per season: `d·max(T − 4 °C, 0)` (Rauschkolb's base, [2]). `T` is the row's annual air plus the cell's seasonal
  anomaly, as `plant_climate` reads it.
- GREEN where the thermal time is positive and the water is adequate: FAO's `P ≥ ½·PET`, or B221's bucket evaporating at least
  half its potential. Otherwise cold-dormant or dry-dormant.
- The WINDOW is the green seasons whose thermal time over 0 °C, counted afresh from the end of each dormancy, overlaps Last &
  Roberts's 0 °C cohort, 85–1 900 dd.
- One year is 401.9 days, in 16 seasons of 25.1 days. Every share below is weighted by area.

**The numbers.**
- **Forms (share of the land):** Grass 32.7 %, Broadleaf 33.8, Scrub 30.3, Conifer 1.5, Tundra 1.4, Bare 0.3.
- **The grass green per season:** s0–s15 =
  97.9, 98.6, 98.3, 89.7, 52.9, 24.7, 12.9, 18.8, 37.9, 59.9, 33.8, 6.2, 2.8, 4.3, 5.1, 59.8 %.
  - Cold dormancy peaks at s6 (86.7 %), at 8 dd a season.
  - Dry dormancy peaks at s12 (96.4 %), at 630–700 dd a season: a hot, dry summer (s11–s14).
  - So the grass's year is a cold winter (s4–s8), a wet spring (s8–s10), a hot dry summer and a wet, warm autumn (s15–s3).
  - Green seasons per node: median 7; 4–9 seasons on 83 % of the grass.
  - FAO's own 5 °C in place of 4 °C moves the green share by at most 9 points (s4–s8).
- **The grass's window: two bands.**
  - An autumn band after the dry dormancy, s15–s3: 59, 98, 94, 56, 35 %.
  - A spring band after the cold, s7–s10: 12, 32, 55, 30 %.
  - It lasts 4–6 seasons on 85 % of the grass.
- **The other forms.**
  - Tundra: its window is all its green seasons (it never reaches 1 900 dd), and 28 % of the tundra is never green.
  - All plants: 6.5 % are green all year, so no window is stated there.
- **CAVEAT.** The autumn band starts at the end of the DRY dormancy, which is FAO's growing-period start. The spring-warming
  thresholds were measured after a COLD winter (Edinburgh), so the autumn band is the law read beyond its calibration body: a
  reading, not a claim that the grasslands bloom in autumn.

**B233, the straight lines.**
- **Measured and cured in the bench.**
  - The first rule counted from the COLDEST season. It drew 2° rectangles on the window count. The cause: the record holds each
    season's air in whole kelvin per 2° climate cell, so two seasons tie over whole cells and the tie's choice followed the
    cells' edges. A transect at 67.9° N, 86–104° E read the count 2 → 3 → 2 on cell edges, and its steps did not follow the row's
    rain or air.
  - The second rule counted from the hemisphere's WINTER SOLSTICE. It drew a step along the equator.
  - The third (the end of each dormancy) draws neither: the same transect reads one value, and the equator shows no seam.
- **What remains is the 8 km world's own lines, not the bench's.**
  - The central continent's straight north coast, followed by a coastal strip of long windows.
  - The eastern continent's straight NW–SE belt.
  - Lowland isotherms along parallels (the row's air is zonal in latitude and height).

**The maps.** All are even longitude–latitude, 1 440 × 720. The sheets are 4 × 4, s0 at top left, row by row. Their names:
`home_form`, `home_thermal` (a sheet), `home_thermal_year`, `home_green` (a sheet), `home_green_count`, `home_bloom` (a sheet),
`home_bloom_count`, `home_bloom_start`. They are kept outside the repo, in the session's scratchpad.

**Sources consulted here.**
- [S], read at source:
  - Last & Roberts 2012 (RBGE Sibbaldia 10, the PDF's text and Table 4);
  - CaraDonna et al. 2014 (PMC3977233);
  - Kühsel & Blüthgen 2015 (PMC4918356);
  - Hicks et al. 2016 (PMC4920406);
  - Nelson et al. 2025 (PMC11910660);
  - Anderson et al. 2024 (Land 13, 99, the PDF);
  - Fang et al. 2016 (Remote Sens. 8, 416, the PDF);
  - Jennings 2001 (Madroño 48, 162);
  - Xin et al. 2018 (Agric. For. Meteorol., quoting Jolly 2005's constants);
  - FAO's AEZ chapter 2; DeMalach et al. 2026's arXiv abstract;
  - the asset records: the Poly Haven API (textures and models), the ambientCG API (flower, meadow, clover, wildflower, lawn,
    daisy, dandelion, grass, ground) and the CGAxis records (60493, 2067247 and searches).
- [2], second-hand (abstracts and summaries): Paruelo & Lauenroth 1996; Al-Mufti et al. 1977; Borer et al. 2014; Liu et al. 2018;
  Rauschkolb et al. 2025; Molau et al. 2005; Fitter et al. 1995; Jolly et al. 2005; Beatley 1974; Szigeti et al. 2016;
  Chen et al. 2009; Shen et al. 2009/2010; Arnold et al. 2010.
- [M], from memory: Grime 1973; Fraser et al. 2015; Hautier et al. 2009; Newman 1973; Tilman 1982/1988; Pierce et al. 2017;
  Silvertown et al. 1999; Milchunas et al. 1988; Collins et al. 1998; Garner & Allard 1920; Réaumur 1735; Dalrymple et al. 2020;
  the hay meadow's dependence on mowing.
