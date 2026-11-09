# The shore's kinds: bog moss, carbonate and black sand, shingle, the wet bands' rise, the rocks' porosity, the wet look

Read-only literature and data pass, 2026-11-09, for the kinds the shore and the wet ground draw beside the beach line
(`beach_sources.md`) and the wet bands (`wetness_sources.md`, both in this folder). Each item gives the source, how it was
read, the numbers, and a verdict on whether it reads only what the game holds. "Read at source" means the primary text,
table or data file was read; "abstract only" and "secondary" (naming the quoting source) mean it was not. Results marked
**(our derivation)**, **(our reading)** or **(computed)** were worked out here; they are not published laws.

**The fold.** Every law colour below is folded exactly as `../2026-11-03/ground_law_colours.md` §1 states: CIE 1931 2°
(CIE 018:2019 table `CIE_xyz_1931_2deg.csv`, 1 nm, 360–830 nm) under illuminant E, through the IEC 61966-2-1 matrix, each
channel divided by its own white integral (`M_E`); each spectrum interpolated linearly onto the 1 nm grid and held flat
outside its range; a set's value is the equal-weight mean of its folded triples (per member kind where kinds are lumped);
Y is `∫ρȳ/∫ȳ`; sRGB 8-bit is the IEC transfer, for reference. **Check:** the script refolds row 13 of the 2026-11-03 table
(splib07a `Sand GrndIsle1`, `GrndIsle2`, `DWO-3-DEL2ar1`) to [0.235, 0.198, 0.137], Y 0.203 — the published row exactly —
and splib07a `Basalt_weathered BR93-43` to Y 0.130 (row 1's note: 0.130). Two sources here start above 360 nm: the SSHADE
Carrère spectra at 430 nm (the flat hold then carries 16.8 % of the B channel's weight) and Mandon & Beck at 420 nm (5.9 %
of B); both spectra are flat to ±0.001 between 420 and 500 nm, so the hold moves B by under 0.001.

---

## 1. The law colours

### 1a. Bog moss (*Sphagnum*): wet, as it grows

**Sources.**
- **Salko, S.-S., Juola, J., Burdun, I., Vasander, H. & Rautiainen, M. (2023).** Intra- and interspecific variation in
  spectral properties of dominant *Sphagnum* moss species in boreal peatlands. *Ecology and Evolution* 13, e10197.
  doi:10.1002/ece3.10197. Data: Salko, Juola, Burdun, Vasander, Hovi & Rautiainen (2023), *Reflectance spectra of nine
  boreal Sphagnum moss species*, Mendeley Data V3, doi:10.17632/wm5fcxdmzd.3 (CC BY 4.0). **Read.** The data file
  (`Reflectance_spectra_of_nine_boreal_Sphagnum_moss_species_raw_V3.csv`, 360 spectra) and its description PDF at source;
  the paper via its PMC full text (PMC10261972), for the grouping and the qualitative findings.
  - Nine species, ten 21.7 × 21.5 cm samples each, southern Finland, May 2022. Nadir biconical reflectance factors, ASD
    FieldSpec 4, 350–2500 nm at 1 nm, a 50 W quartz-halogen lamp at 40° zenith, Spectralon white reference.
  - Each sample measured four times: fresh (0 h, 4–6 h after collection; the samples were collected waterlogged and
    carried in lidded boxes), 24 h, 48 h and one week, drying in an open box at 20.5 °C and 29 % air humidity.
  - Moisture = (F_w − D_w)/F_w (water as a share of the fresh mass; the dry mass after two months of drying).
- **Unger, S., Vargas, S., May, J. & Oberbauer, S. (2020–2021).** *Arctic Moss Spectral Reflectance Desiccation Experiment
  From Samples Collected in Northern Alaska.* EcoSIS, doi:10.21232/qexH8UoJ (PDDL). **Read.** The data file
  (`peter_moss_subset.csv`, 48 spectra) and the EcoSIS metadata at source. *S. capillifolium* and *S. lenense*, Toolik and
  Imnavait Creek; saturated with deionised water, then measured as they dried. SVC HR-1024i, contact probe at 45°, 4° FOV,
  tungsten lamp; four scans per sample averaged. The column "Moss Moisture %" runs 0.21–0.88; its definition is not in the
  metadata (taken here as the same water share of fresh mass, UNVERIFIED). Linked paper: Nelson, P. R. et al., *Remote
  Sensing of Tundra Ecosystems using High Spectral Resolution Reflectance: Opportunities and Challenges*,
  doi:10.1002/essoar.10508585.1 (not read).
- Context, not folded: Bryant, R. G. & Baird, A. J. (2003), The spectral behaviour of *Sphagnum* canopies under varying
  hydrological conditions, *GRL* 30(3), 1134, doi:10.1029/2002GL016053; Harris, A., Bryant, R. G. & Baird, A. J. (2005),
  Detecting near-surface moisture stress in *Sphagnum* spp., *Remote Sens. Environ.* 97, 371–381 (both abstract only:
  their moisture signals are SWIR/NIR ratios and the 1.2 µm water band, no visible numbers in the abstracts); Vogelmann,
  J. E. & Moss, D. M. (1993), Spectral reflectance measurements in the genus *Sphagnum*, *Remote Sens. Environ.* 45,
  273–279 (not read).

**The folds (Salko et al., the fresh state 0 h and one week; equal weight per sample within a species).**

| Species (Salko's group) | 0 h moisture | 0 h fold | Y | 1 w moisture | 1 w fold | Y |
|---|---:|---|---:|---:|---|---:|
| *S. angustifolium* (oligo-ombro.) | 90.3 % | [0.066, 0.044, 0.007] | 0.047 | 80.9 % | [0.128, 0.098, 0.027] | 0.101 |
| *S. cuspidatum* (oligo-ombro.) | 98.7 % | [0.054, 0.043, 0.015] | 0.044 | 98.4 % | [0.050, 0.043, 0.010] | 0.043 |
| *S. fuscum* (oligo-ombro.) | 92.6 % | [0.049, 0.020, 0.006] | 0.027 | 87.4 % | [0.074, 0.039, 0.012] | 0.046 |
| *S. rubellum* (oligo-ombro.) | 94.4 % | [0.054, 0.014, 0.010] | 0.024 | 92.3 % | [0.047, 0.025, 0.009] | 0.030 |
| *S. centrale* (mesotrophic) | 91.6 % | [0.074, 0.075, 0.015] | 0.071 | 74.3 % | [0.144, 0.143, 0.051] | 0.137 |
| *S. girgensohnii* (mesotrophic) | 87.1 % | [0.048, 0.066, 0.006] | 0.058 | 49.3 % | [0.105, 0.124, 0.037] | 0.113 |
| *S. riparium* (mesotrophic) | 88.9 % | [0.030, 0.042, 0.005] | 0.036 | 64.4 % | [0.090, 0.101, 0.032] | 0.094 |
| *S. fallax* (mesotrophic) | 91.6 % | [0.039, 0.054, 0.005] | 0.047 | 73.9 % | [0.098, 0.121, 0.026] | 0.109 |
| *S. capillifolium* (ecotone; left out of Salko's groups) | 89.9 % | [0.064, 0.048, 0.010] | 0.050 | 73.1 % | [0.127, 0.113, 0.040] | 0.112 |
| **Nine species, equal weight** | 91.7 % | **[0.053, 0.045, 0.009]** | **0.045** | 77.1 % | [0.096, 0.090, 0.027] | 0.087 |
| Mesotrophic four | | [0.048, 0.059, 0.008] | 0.053 | | [0.109, 0.122, 0.037] | 0.113 |
| Oligo-ombrotrophic four | | [0.056, 0.030, 0.010] | 0.036 | | [0.075, 0.051, 0.014] | 0.055 |

Spread (0 h): the species' Y 0.024–0.071; the 90 samples' Y quartiles 0.031 / 0.044 / 0.056.

**Wet against dry.**
- **Unger et al. (computed):** saturated (moisture ≥ 0.8, n = 18) [0.061, 0.040, 0.013], Y 0.044; middle (0.5–0.6,
  n = 14) [0.104, 0.068, 0.026], Y 0.075; dry (0.2–0.3, n = 16) [0.149, 0.103, 0.046], Y 0.111 — **drying from saturation
  to a fifth of the fresh mass in water raises the visible about 2.5 times**, and the blue the most (B 0.013 → 0.046).
- **Salko et al. (computed):** 0 h → one week (91.7 → 77.1 % moisture) raises Y 0.045 → 0.087. Their text (at source,
  qualitative): drying made the mosses "whitish in appearance"; the mesotrophic and intermediate species rose "much"
  in the VIS, NIR and SWIR after a week, the ombrotrophic hummock and hollow species changed little (*S. cuspidatum* kept
  98 % water); between-species differences were smallest at 0 h, "mainly in the VIS". The water-sensitive bands are SWIR
  (1100–1900 nm).
- The two independent sets agree at saturation (Y 0.045 and 0.044).

**Law colour.** A hydrophyte cover on saturated ground is, by its own law, wet: **the nine species' fresh mean,
[0.053, 0.045, 0.009], Y 0.045** (sRGB 65, 60, 23), field-moist (87–99 % water). The very low blue is chlorophyll and
carotenoid absorption, not a fold artefact (every species folds positive). The dried state (Unger's 0.2–0.3 set,
[0.149, 0.103, 0.046], Y 0.111) is the drought end. A choice between Salko's two groups is a reading of the ground's
nutrient state the game does not hold; the nine-species mean stands until a law names it. **Verdict: measured, two
independent sources, lab geometry; Earth's *Sphagnum* is the model (B176 Q2: Earth's plant laws the stated model, the
leaf's hue by the star).** Wet-ground mosses other than *Sphagnum* (fen "brown mosses") were not found in an open
library; ORNL DAAC's *ABoVE: Ground-based Reflectance Spectra of Vegetation at Multiple Sites Across Alaska*
(doi:10.3334/ORNLDAAC/1980; 98 species) may hold some — not checked (Earthdata login).

### 1b. White carbonate beach sand

**No measured spectrum of a natural, dry carbonate beach sand was found** in the libraries reachable on 2026-11-09:
splib07a (no coral, shell, ooid or carbonate sand), ECOSTRESS (its carbonate sands are crushed lithified limestones),
EcoSIS (none), SSHADE (none found by its index or web search). RELAB (Brown/PDS) could not be searched: the PDS
Geosciences Node's RELAB bundle pages answered "webpage unavailable" and the Spectral Library search is a form-only
interface. The values below are readings, not the method's fold of a beach sand.

| Reading | Source and samples | Fold or value | Y |
|---|---|---|---:|
| Biogenic aragonite (upper bound) | splib07a `Aragonite GDS1073` (ASDNGc): "purified from snail shells" (Rio Grande deltaic floodplain), XRD aragonite with trace calcite | [0.888, 0.852, 0.785] (sRGB 242, 238, 229) | 0.857 |
| Calcite powder | splib07a `Calcite GDS304 75-150um` (ASDFRb): ground Iceland spar | [0.870, 0.872, 0.861] | 0.871 |
| Natural ooid sand, 657 nm only | Zhang & Voss 2006 (item 7c), *Sample A*: Bahamas ooid sand, 0.25–0.5 mm, rinsed and bleached | directional albedo dry ≈ 0.58–0.62 over 0–65° incidence (their Fig. 2) | — |
| Natural shell hash, 657 nm only | Zhang & Voss 2006, *Sample G*: broken shells 0.125–0.25 mm, "the highest albedo values" of their sediments | reflectance factor ≈ 0.7–0.85 at normal incidence (their Fig. 1, read off the plot) | — |
| Crushed oolitic limestone (refused) | ECOSTRESS JHU `limestone_4`, `limestone_7` coarse (500–1500 µm) | [0.181, 0.156, 0.124]; [0.273, 0.191, 0.110] | 0.160; 0.207 |

The JHU powders are crushed Paleozoic oolites with micrite, silica and iron staining, not a modern carbonate sand; they are
refused for this row. Zhang & Voss state that "most particulate samples we have measured in past years show a very weak,
or no, color dependence in the visible range", so their single red band is a level, not a hue.

**A candidate (our derivation, INFERRED, not the method's fold):** the shell aragonite's spectrum scaled so that its
657 nm value (0.889) equals the natural ooid sand's dry albedo (0.58–0.62): **[0.600, 0.575, 0.530], Y 0.579** at 0.60
(sRGB 203, 200, 192; range [0.580, 0.556, 0.512] to [0.620, 0.595, 0.548]). It rests on two assumptions — the beach
sand's hue is the shell mineral's, and the albedo-level change from powder to natural sand is grey — neither measured.
**Verdict: the carbonate beach's law colour is OWED a measured natural spectrum** (a RELAB search when the node is back,
or a measurement); the candidate stands only if the owner accepts the inference.

### 1c. Black basaltic beach sand

**Law colour (one sample):** Mandon, L. & Beck, P. (2018), *Vis-NIR reflectance spectra of basalts (raw pieces and
powders)*, SSHADE/ROMA (OSUG Data Center), doi:10.26302/SSHADE/EXPERIMENT_LM_20220303_BAS; spectrum
`SPECTRUM_LM_20220422_LM17` "Basaltic sand", Vík shoreline black sand beach, southern Iceland (63.41° N, 19° W), loose
coarse grains (pyroxene, plagioclase, olivine), dry in ambient air, i = 0°, e = 30°, 420–2700 nm at 20 nm, Spectralon
calibrated (SHADOWS spectro-gonio radiometer, IPAG). Publication: "Mandon et al., 2022, Earth Space Sci., 9, e01871" as SSHADE cites it
(not read). **Read.** The VOTable at source. **Fold: [0.040, 0.038, 0.038], Y 0.039** (sRGB 56, 55, 55): nearly neutral.

**Checks.**
- **Carrère, V. (2007),** *Vis-NIR reflectance spectra of Iceland sand wetted with water and dried in ambiant air at
  38 °C*, SSHADE/SSTONE, doi:10.26302/SSHADE/EXPERIMENT_VC_20070129_001 (read at source: 29 VOTables). "Iceland black
  sand (Vik)", 125–2000 µm, ASD FieldSpec3, i = e = 0°. The driest spectrum (2.60 % water) folds to [0.070, 0.061, 0.057],
  Y 0.063; the 28 wetter ones (3–30 % water) fold to Y 0.032–0.061 with no monotone trend. At i = e = 0 the opposition
  peak brightens a dry sand and the water's mirror reflection enters the sensor on a wet one, so this series is a check
  of level only.
- **Hawaiian basaltic sand by grain size** (Daydou, Y. 2007, SSHADE, doi:10.26302/SSHADE/EXPERIMENT_YD_20220407_010;
  Souchon, A. L. et al. 2011, *Icarus* 215, 313–331, not read): five bands 559–960 nm only, so not foldable. At 559 nm,
  i = 30°, e = 0° (read at source): 45–75 µm 0.124; 75–125 µm 0.087; 125–250 µm 0.070; 250–500 µm 0.051; 500–1000 µm
  0.037; 1000–2000 µm 0.036. **Finer basalt sand is brighter**; beach-sized grains (0.25–1 mm) sit at 0.037–0.051.
- **Zhang & Voss 2006** (item 7c): volcanic black beach sand, Big Island, Hawaii, 0.5–1 mm: directional albedo at 657 nm
  ≈ 0.028 at normal incidence (their Fig. 3, read off the plot), and water wetting "decreased the dry albedos by 35 %".

**Verdict: measured, natural, dry, the beach's own grain; Y 0.039 agrees with the Hawaiian 0.5–1 mm sands (0.036–0.037 at
559 nm) and with Zhang & Voss (0.028).** The grain-size trend is a reading: a finer basalt sand would read brighter.

### 1d. Beach shingle (gravel)

**No measured spectrum of beach shingle or gravel was found** (as for scree, row 11 of the 2026-11-03 table). The law
colour should be the **source rocks' own law colours** (rows 1–5 of the 2026-11-03 table, or row 6's mean where the
coast's rock is mixed), for three reasons: (1) a shingle clast is a piece of the coast's rock, abraded but not altered — its
surface is the rock's surface, at the centimetre scale where the rock rows were measured on hand specimens and natural
faces; (2) the shingle's composition follows its source (item 3: provenance; item 4: shingle is fed from cliffs,
glacial deposits and steep rivers of the hinterland), so the mix of clasts is the mix of source rocks; (3) the
wave-rounded surface is a fresh-to-lightly-weathered one, between the rock rows' weathered surfaces and splib07's fresh
interiors (row 1's note: fresh basalt Y 0.094 against weathered 0.130–0.159). **Verdict: inherit the rock rows; no new
fold. The wet shingle's darkening is the rough-solid case of item 7b (Lekner & Dorf).**

### 1e. The four in the method's format

| Kind | Spectra (sample IDs) | Surface | Linear Rec.709 | sRGB 8-bit | Y |
|---|---|---|---|---|---|
| Bog moss (*Sphagnum*), fresh | Salko et al. 2023 (doi:10.17632/wm5fcxdmzd.3): nine species × 10 samples, the 0 h spectra, equal weight per species | lab nadir BRF, field-moist (87–99 % water) | **[0.053, 0.045, 0.009]** | 65, 60, 23 | 0.045 |
| (bog moss, dried — the drought end) | Unger et al. EcoSIS (doi:10.21232/qexH8UoJ): *S. capillifolium* + *S. lenense*, moisture 0.21–0.29 (n = 16), equal weight per species | lab contact probe | [0.149, 0.103, 0.046] | 108, 90, 61 | 0.111 |
| White carbonate sand | **NONE MEASURED.** Candidate: splib07a `Aragonite GDS1073` scaled to Zhang & Voss 2006's ooid sand (0.60 at 657 nm) — INFERRED | — | [0.600, 0.575, 0.530] (candidate) | 203, 200, 192 | 0.579 |
| Black basaltic sand | SSHADE `SPECTRUM_LM_20220422_LM17` (Mandon & Beck 2018), Vík black sand beach | lab BRF, i 0° e 30°, dry, natural | **[0.040, 0.038, 0.038]** | 56, 55, 55 | 0.039 |
| Beach shingle | none — the source rock's row (2026-11-03 rows 1–5; row 6 where mixed) | — | the rock's | — | — |

---

## 2. The carbonate beach: where carbonate grains are made

### 2a. The tropical (reef) carbonate factory: Laugié et al. 2019, on Kleypas et al. 1999

**Citation.** Laugié, M., Michel, J., Pohl, A., Poli, E. & Borgomano, J. (2019). Global distribution of modern
shallow-water marine carbonate factories: a spatial model based on environmental parameters. *Sci. Rep.* 9, 16432.
doi:10.1038/s41598-019-52821-2 (CC BY). **Read.** At source (PMC6848134; the thresholds re-checked here). Data: AquaMODIS
summer and winter SST and productivity, Aquarius salinity (SSS), GEBCO 2014; the model maps today's factories with 82 %
accuracy.

- **Photozoan-T (tropical, reef) factory:** "Two critical thresholds are thus identified: (i) **24 °C as the minimum SST for
  the carbonate factory production** and (ii) **18 °C as the minimum SST for the carbonate factory persistence**"; "SST has
  to rise above 24 °C during summer"; the 18 °C is the YEARLY MINIMUM ("as demonstrated by Kleypas et al., the yearly
  temperature minimum of 18 °C is a critical threshold"); "The 30.5 °C threshold corresponds to the maximum SST that the
  photozoan-T factory can withstand". SSS 30–40 psu. Water that stays above 18 °C but never reaches 24 °C has no such
  factory (SW Australia).
- **Photo-C (warm-temperate):** SST "either a strong seasonality ranging from 10 °C to 28 °C" or 18–24 °C all year;
  SSS > 33 psu; low productivity (< 0.04 m⁻¹).
- **Heterozoan-C (cool-water):** SST 0–28 °C, "no specific SST values could be determined"; SSS 30–40 psu; primary
  productivity the main control.
- **Terrigenous input is a categorical MASK, not a law:** "High terrigenous" (and "Arctic domain") masks every carbonate
  factory; "Low terrigenous" masks every factory but heterozoan-C.

**Kleypas, J. A., McManus, J. W. & Meñez, L. A. B. (1999).** Environmental limits to coral reef development: where do we
draw the line? *Am. Zool.* 39(1), 146–159. doi:10.1093/icb/39.1.146. **Abstract only** (about 1 000 reef sites; the
temperature and salinity limits "very near those determined by previous researchers"; nutrients "not obvious at the scale
of this analysis"; lower aragonite saturation and light, which covary with temperature, "may also be limiting" at high
latitude). Its limits as quoted by Guan, Hohn & Merico 2015 (*PLoS ONE* 10, e0128831, Table 1; secondary): **temperature
16.0–34.4 °C, salinity 23.3–41.8 psu, aragonite saturation Ω ≥ 3.28, nitrate ≤ 3.34 and phosphate ≤ 0.54 µmol/L**; which
statistic each is (weekly minimum, monthly, annual) is not stated there. Guinotte et al. 2003 (*Coral Reefs* 22, 551; via
Yara et al. 2012, *Biogeosciences* 9, 4955, secondary): reefs where SST > 18.4 °C in the coldest months and ≤ 31.1 °C in
the hottest; Ω < 3 "extremely marginal", 3–3.5 "marginal", ≥ 3.5 "adequate". Guan et al.'s own annual-mean limits:
21.7–29.6 °C, 28.7–40.4 psu, Ω ≥ 2.82.

### 2b. The associations: Lees & Buller 1972, Lees 1975, Halfar et al.

- **Lees, A. & Buller, A. T. (1972).** Modern temperate-water and warm-water shelf carbonate sediments contrasted. *Marine
  Geology* 13, M67–M73. doi:10.1016/0025-3227(72)90011-4. **Lees, A. (1975).** Possible influence of salinity and
  temperature on modern shelf carbonate sedimentation. *Marine Geology* 19, 159–198. doi:10.1016/0025-3227(75)90067-5.
  **Not read** (abstracts blocked; search snippets of the publisher abstracts, secondary): chlorozoan "virtually restricted
  to warm, tropical waters"; foramol "characteristic of temperate waters but also extends well into the tropics"; the
  distributions "cannot be explained in terms of water temperature alone" — salinity and temperature compensate; "even at
  high temperatures the chlorozoan association does not develop if the salinity falls below a certain value"; the annual
  minimum and mean temperatures appear to be the main limits on chlorozoan; chloralgal where calcareous green algae
  dominate, often at raised salinity. A dictionary summary (secondary, unverified): chlorozoan where the water is "always
  above 20 °C" at 32–40 ‰, foramol where it "often falls below 15 °C". **The 1975 diagram's boundary values were not
  read.** Laugié et al. call Lees 1975's temperature–salinity diagrams the only earlier quantitative scheme.
- **Halfar, J. et al. (2004).** *Geology* 32, 213. doi:10.1130/G20298.1. **Abstract only:** along the Gulf of California
  at 35 ‰, coral-reef production at a minimum temperature of 18.6 °C, red-algal at 16 °C, mollusc–bryozoan at 13.7 °C;
  nutrients (chlorophyll a) a co-control. Halfar et al. 2006 (*Sedimentology* 53, 297; abstract only): coral factory SST
  mean 25 °C (18–31), chl a 0.25 mg m⁻³; red algal 23 °C (18–30), 0.71; mollusc–bryozoan 20 °C (13–29), 2.2.

### 2c. Cold-water carbonate, and the carbonate share of a beach

- **James, N. P. (1997).** The cool-water carbonate depositional realm. In James & Clarke (eds.), *Cool-Water Carbonates*,
  SEPM Spec. Publ. 56, 1–20. doi:10.2110/pec.97.56.0001. **Abstract only:** "Modern cool-water, temperate, platform
  carbonates accumulate in seawater that is generally colder than 20 °C"; the Heterozoan Association "occur[s] worldwide";
  "polar and subpolar shelf carbonates are Heterozoan, are prolific at ice-fronts"; the shelf's style is "determined by local
  terrigenous clastic sediment input, oceanography, nutrient supply and sea-level history". So carbonate (shell, foramol)
  sand forms in cold water too; the warm-water threshold decides the REEF (chlorozoan, photozoan) factory, not carbonate as
  such.
- **Moberly, R., Baver, L. D. & Morrison, A. (1965).** Source and variation of Hawaiian littoral sand. *J. Sediment.
  Petrol.* 35(3), 589–598. doi:10.1306/74D712FD-2B21-11D7-8648000102C1865D. **Abstract only:** "Relative abundance of each
  type [detrital and organic sand] depends on recency of volcanism, intensity of weathering near source and vigor of growth
  of marine organisms … Detrital grains are chiefly basalt but locally include much olivine or basalt glass. Organic grains
  are from Foraminifera, mollusks, red algae, echinoids, corals and Halimeda." The per-beach fractions were not read. Its
  precursor, Moberly, R. (1963), *Coastal Geology of Hawaii*, Hawaii Institute of Geophysics Report 41 (at source): "the
  volcanic content of sand in individual beaches increases to the south and east, both for single islands and for the
  chain as a whole" (toward the younger islands); at the Waimea River, Kauai, the beach is "predominantly … volcanic sand
  … deposited by the Waimea River" with "a gradual decrease westward in the percentage of volcanic components as the
  calcareous grains found in shallow water are added to dilute the volcanic component"; one beach "about 10 percent detrital
  grains and the remainder calcareous".
- **No published law or regression giving the carbonate SHARE of a beach sand** from water temperature or from terrigenous
  supply was found. What exists: Laugié's categorical terrigenous mask; Mount 1985's descriptive mixed-sediment
  classification (*Sedimentology* 32, 435; abstract only); Moberly's qualitative controls (supply of fresh volcanic or
  river detritus against the growth of carbonate organisms, diluted along the shore).

**Verdict for the game (our reading).** The carbonate beach's FACTORY reads the sea's temperature by published thresholds:
the reef (photozoan) factory where the yearly minimum SST ≥ 18 °C and the summer SST ≥ 24 °C (and ≤ 30.5 °C), SSS
30–40 psu (Laugié 2019, Kleypas 1999) — the yearly minimum, not the annual mean; a cool-water (heterozoan) shell factory
at any SST 0–28 °C, governed by productivity, not temperature. Its SHARE in a beach is a budget — carbonate production
against the terrigenous sand supply (the rivers' load, the cliffs, fresh volcanics) — which no source states as a law; a
supply-against-production share would be a construction, owed its own law before it is built. The game holds a seasonal
SST (the climate record) and the rivers' discharge; it does not hold a carbonate production rate or a terrigenous sand
flux.

## 3. The sand's mineral from its source

- **Dickinson, W. R. & Suczek, C. A. (1979).** Plate tectonics and sandstone compositions. *AAPG Bull.* 63, 2164–2182.
  doi:10.1306/2F9188FB-16CE-11D7-8645000102C1865D. **Abstract only:** "Detrital framework modes … are a function of
  provenance types governed by plate tectonics": "quartzose sands from continental cratons", "arkosic sands from uplifted
  basement blocks", "volcaniclastic lithic sands and more complex volcano-plutonic sands derived from magmatic arcs",
  "recycled orogenic sands, rich in quartz or chert plus other lithic fragments". The numeric QFL field boundaries (here and
  in Dickinson 1985) were not read.
- **Garzanti, E., Andò, S., Malusà, M. & Vezzoli, G. (2010).** Understanding bias in provenance studies. EGU General
  Assembly, EGU2010-1143. **Read.** At source: "provenance signals issued from source rocks become progressively blurred by
  multiple noises in the sedimentary environment ('environmental bias') … and finally during post-depositional history
  ('diagenetic bias')"; minerals are "segregated … according to their size, density and shape"; "heavy-mineral
  concentration can increase by an order of magnitude due to selective-entrainment effects"; "extensive chemical
  dissolution can occur even prior to deposition during weathering in hot humid climates". Garzanti, Andò & Vezzoli 2009
  (*EPSL* 277, 422–432; secondary): composition depends on grain size through settling equivalence, which a density
  correction removes. Garzanti 2016 (*Sed. Geol.* 336, 3–13): not read.
- **Garzanti, E. et al. (2015).** *Sedimentology* 62, 971–996. doi:10.1111/sed.12169. **Abstract only.** Along a
  ~1 750 km beach and dune cell fed by the Orange River: "Mechanical wear is unable to modify the relative abundance of
  detrital components, including pyroxene and mafic volcanic rock fragments traditionally believed to be destroyed
  rapidly"; the exceptions are soft sedimentary and metasedimentary lithics (lost at the sea) and micas (winnowed offshore);
  amphibole is depleted, garnet kept; "No detrital mineral displays a significant increase in grain roundness after 300 to
  350 km of longshore transport"; "Selective mechanical breakdown can be largely neglected in quantitative provenance
  analysis." (Against it, Moberly 1969 found basalt-rich sands abrading faster than calcareous ones — secondary, a snippet.)
- **Morrone, C., De Rosa, R., Le Pera, E. & Marsaglia, K. M. (2017).** *Geol. Mag.* 154(4), 804–828.
  doi:10.1017/S001675681600042X. **Abstract only:** on Lipari's volcanic-island beaches "the analysed sands preserve the
  source rock(s) provenance signals"; pumice makes gravel or silt, not sand.
- **Black (basaltic) sand.** Moberly 1963 (at source): Kaimu, Hawaii, "composed almost entirely of volcanic glass and lava
  fragments (glass predominating)"; lava entering the sea shatters into littoral cones, "and waves have eroded and
  redeposited these glassy sands, making black-sand beaches" (Kalapana; the 1955 and 1960 Puna flows). Moberly et al. 1965:
  detrital grains "chiefly basalt but locally include much olivine or basalt glass". The Vík sand of item 1c is pyroxene,
  plagioclase and olivine (its SSHADE record). No Iceland or Canary provenance paper was read.
- **Quartz–feldspar sand from felsic hinterlands: van de Kamp, P. C. (2010).** *J. Sediment. Res.* 80, 895.
  doi:10.2110/jsr.2010.081. **Abstract only:** over 600 first-cycle sands from felsic basement (non-marine): glacial climates
  give sediments "mineralogically and chemically similar to their source rocks"; "humid tropical climates yield quartz-rich
  sands"; in arid and semi-arid climates "feldspar is commonly more abundant than quartz, and plagioclase > K-feldspar
  (except in the cases of granite source rocks)"; in temperate to subtropical climates "mafic silicates and feldspars are
  destroyed so that the sands range from arkoses … to subarkoses". Le Pera & Critelli 1997 (*Sed. Geol.* 110, 81–97):
  quartzofeldspathic, carbonate-rich and quartzolithic beach-sand provinces by source (snippet only; numbers not read).

**Verdict (our reading).** The published basis supports "the beach's lithic part takes the coast's rock composition" for
FIRST-CYCLE sand: sands "preserve the source rock(s) provenance signals" (Morrone 2017) and longshore wear does not reset
them (Garzanti 2015). Its caveats, each a law the game partly holds: the source is the whole DRAINAGE that feeds the coast,
not only the coastal rock (Moberly's Waimea; the river's own basin, which the game routes); longshore mixing dilutes it
along the shore (Moberly); the source climate's weathering removes feldspar and mafic minerals before deposition (van de
Kamp: humid tropics → quartz-rich, glacial → like the source; the game holds the climate and the weathering degree of the
soil laws); hydraulic sorting by size and density concentrates heavy minerals (Garzanti 2009, 2010); soft sedimentary
lithics, micas and pumice leave. The quantitative climate-to-composition transfer (how much feldspar a given weathering
removes) was not found as a law.

## 4. Shingle beaches: what decides gravel against sand

**No quantitative law deciding gravel against sand on a coast was found.** The literature read makes it a matter of
SUPPLY (what grain the hinterland delivers) and inheritance; the waves sort, shape and slope what is supplied.

- **Jennings, R. & Shulmeister, J. (2002).** A field based classification scheme for gravel beaches. *Marine Geology* 186,
  211–228. doi:10.1016/S0025-3227(02)00314-6. **Read.** At source (open copy, VLIZ). 42 New Zealand beaches in three types:
  pure gravel (tanβ 0.08–0.24); mixed sand-and-gravel, MSG (tanβ 0.04–0.13, grain 0.5 to −6 φ = 0.71–64 mm, Iribarren
  0.7–1.95, 30–80 m wide); composite (a sandy lower terrace at 0.03–0.1 under a gravel upper part at 0.1–0.15). The types
  are told apart by the Iribarren number, width, mean grain and storm-berm height. "What controls the development of one
  beach type over another is yet to be determined; however, certain factors such as sediment supply and antecedent
  geology are likely to be significant." Pure gravel and MSG beaches share one deep-water wave regime. On grains over about
  1.5 mm the swash infiltrates enough to carry material onshore (citing Masselink & Li 2001); sand in the mix lowers the
  permeability and the slope (citing Carter & Orford 1984).
- **Woodruff, J. D. et al. (2021).** Grain size and beach face slope on paraglacial beaches of New England, USA. *Marine
  Geology* 438, 106527. doi:10.1016/j.margeo.2021.106527. **Read.** At source. "Glacial till and outwash/fluvial deposits
  are the primary sources of gravel and sand to local beaches … the relative contribution of these two sources serve as the
  predominant control on aggregate beach grain size"; the ocean's forcing is secondary. MSG beaches are studied on the
  hinterland-fed coasts of southern New Zealand and the Mediterranean and on the paraglacial coasts of the British Isles,
  eastern Canada and the US Northeast. The sand and gravel modes are separated by a gap centred at 0.5–4 mm, "likely
  inherited from sourcing materials". With more than 25 % sand the face slope follows the SAND mode's D50, with "little
  relation" to the bulk D50 above about 1 mm. Bagnold 1940's permeability classes (as quoted): gravel D50 > 3 mm good
  through-flow, coarse sand 0.5–3 mm poor, sand < 0.5 mm virtually none.
- **The sand share that turns a gravel beach into a sandy one:** Defra/Environment Agency R&D Technical Summary FD1923,
  *Influence of permeability on the performance of shingle and mixed beaches* (summary read at source; the full report not
  read): the sand percentage "should not exceed the critical value corresponding to a given sand and gravel size (normally
  in the range of 30% to 40%)". Secondary only: "as little as 25 % (by volume) sand" makes a gravel beach behave like a
  sand beach (a UBC thesis, unconfirmed); "even 20 % sand reduces hydraulic conductivity by an order of magnitude" (Mason
  et al. 1997, via a 2014 *Coastal Engineering* paper).
- **Orford, J. D., Forbes, D. L. & Jennings, S. C. (2002).** Organisational controls, typologies and time scales of
  paraglacial gravel-dominated coastal systems. *Geomorphology* 48, 51–85. **Abstract only:** the controls are the clasts'
  size and shape, the supply, storm runup, relative sea-level change and the basement (accommodation); barriers break down
  when the supply is exhausted.
- **Buscombe, D. & Masselink, G. (2006).** Concepts in gravel beach dynamics. *Earth-Sci. Rev.* 79, 33–52. **Abstract
  only:** gravel-beach behaviour turns on the grain size's variation in space and time and on the beach step; no supply
  law.
- **Carter, R. W. G. & Orford, J. D. (1993)**, *J. Coastal Res.* SI 15, 158–179: not read (known only through the two
  papers above: single-slope against composite forms; swash- against drift-aligned barriers).
- **Where:** no paper read gives a latitude or glaciation statistic. Qualitatively, gravel coasts sit on PARAGLACIAL
  (formerly glaciated) mid- to high-latitude coasts and on coasts fed by steep rivers or hinterlands. Cliff erosion of
  conglomerate or flint as a source was not stated in anything read at source.

**Sunamura 1984 on gravel.** Sunamura's paper was not read (closed); **the grain range of its calibration data was not
found** in any source reachable (Okazaki & Sunamura, Kim et al. 2014 (*J. Measurements in Engineering* 2(1), secondary),
Woodruff 2021). What is known: Okazaki & Sunamura's own field check is at D = 0.34 mm and their flume berms reach 5.2 mm
(`beach_sources.md` 1b, which cites it as 1994; GEOLIS lists it as 1995 — one paper, the year not checked);
Kim et al. report Sunamura's comparison plots "display wide scattering". Against Bujan et al. 2019's Earth-wide data
(`beach_sources.md` 2a–2c) the formula reaches the top of the spread for gravel and is extrapolated for cobbles; above
about 1 mm the measured slopes plateau at 0.1–0.2 and pure gravel steepens again (Bujan, via Woodruff, secondary).
**Verdict: Sunamura is not shown to be calibrated for gravel; for a shingle beach the face slope has only readings (Jennings
& Shulmeister's 0.08–0.24 for pure gravel; Bujan's p50 0.14–0.19 at 8–64 mm) — no law found.** Poate et al. 2016
(gravel runup and slope, *Coastal Engineering*) was not read and may be the gravel law to look at next.

**Verdict for the game (our reading).** The beach's grain is its supply's (the chain in `beach_sources.md` step 3): gravel
where the coast's loose material or the river's competence grain is ≥ 2 mm, sand below, a mixed beach drawn by its sand
share (sandy behaviour above ~25–40 % sand, FD1923). The supply itself — glacial till and outwash, steep rivers, cliffs —
is the hinterland's, which the game holds as the point laws' loose material, the glacial epoch (B210) and the river's
competence. No wave-energy threshold decides gravel against sand.

## 5. Capillary rise above a water table by grain

**Jurin's law.** **h = 2σ·cosθ / (ρ_w·g·r)**: h the rise, σ the water's surface tension, θ the contact angle (0 for clean
mineral grains wetted by water, an assumption), ρ_w the water's density, g the body's gravity, r the effective pore radius.
- **σ(T) is itself a law:** IAPWS R1-76(2014), *Revised Release on Surface Tension of Ordinary Water Substance*:
  σ = 235.8·τ^1.256·(1 − 0.625·τ) mN/m, τ = 1 − T/647.096 K (not re-read here; the formula as widely reproduced).
  Computed: 75.65 / 74.22 / 72.74 / 71.19 mN/m at 0 / 10 / 20 / 30 °C. At 20 °C, 2σ/(ρ_w·g) = 1.486·10⁻⁵ m² on Earth.
- **The rise scales as σ(T)/(ρ_w·g)**: for the same grains a body with half Earth's gravity draws twice the band.

**The pore radius from the grain (all secondary; the textbooks were not read).**
- Fetter, *Applied Hydrogeology*: r = 0.2·D10 as the capillary tube's RADIUS (via Pollack Periodica 15(2), 118 (2020),
  Table I, and a Western Michigan University group).
- Holtz & Kovacs, *An Introduction to Geotechnical Engineering*: an effective pore DIAMETER of about 0.2·D10 (a search
  summary). The two conventions differ by a factor of 2 in h.
- Hazen's form as Terzaghi & Peck quote it: **h_c = C/(e·D10), C = 0.1–0.5 cm²** (via Alsalih 2022, citing Peck, Hanson &
  Thornburn 1974, *Foundation Engineering* 2nd ed.; Terzaghi & Peck 1948 not read). Under Jurin this is r = k·e·D10 with
  k = 2σ/(ρ_w·g·C).
- An Earth-gravity log fit, h_c (mm) = −990·ln D10 (mm) − 1540 for D10 = 0.006–0.2 mm (attributed to Lu & Likos 2004 and
  to Lane & Washburn, secondary): it reproduces the active rises at the fine end (352 against 359 cm at 0.006 mm) but gives
  5 cm against 28 cm at 0.2 mm and goes negative above 0.21 mm; being a fit at Earth's g it cannot be carried to another
  body. Refused.

**Lane & Washburn 1946 read through Jurin (computed; their Table 1 confirmed at source by the literature pass — the D10,
void ratios, passive and active rises as in `wetness_sources.md` §5b, the void ratio of the D10 0.02 mm sand 0.48 in the
capillarimeter and 0.68 in the open tube, of the silt 0.95 and 0.93):**

| D10 (mm) | e (open tube) | Active rise (cm) | r_eff from Jurin (mm) | r_eff / D10 | r_eff / (e·D10) | Passive rise (cm) | Jurin with r = 0.2·D10 (cm) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.82 | 0.27 | 5.4 | 0.275 | 0.34 | 1.24 | 6 | 9 |
| 0.30 | 0.28 | 19.5 | 0.076 | 0.25 | 0.91 | 20 | 25 |
| 0.20 | 0.45 | 28.4 | 0.052 | 0.26 | 0.58 | 20 | 37 |
| 0.11 | 0.27 | 82.0 | 0.018 | 0.16 | 0.61 | 60 | 68 |
| 0.06 | 0.45 | 106.0 | 0.014 | 0.23 | 0.52 | 68 | 124 |
| 0.03 | 0.36 | 165.5 | 0.009 | 0.30 | 0.83 | 112 | 248 |
| 0.02 | 0.68 | 239.6 | 0.0062 | 0.31 | 0.46 | 120 | 372 |
| 0.006 (silt) | 0.93 | 359.2 | 0.0041 | 0.69 | 0.74 | 180 | 1 238 |

- Across the sands the effective pore radius is **0.16–0.34·D10** (Fetter's 0.2 inside it); the silt's is 0.69·D10.
  As r = k·e·D10, k = 0.46–1.24 (mean 0.74) — Hazen's C = 0.12–0.32 cm², inside Terzaghi & Peck's 0.1–0.5.
- Lane & Washburn's own conclusion (at source, via the pass): the rise "should be determined as the active capillary rise
  from longtime open tube tests"; the capillarimeter value "is not considered comparable to the case in nature". They give
  no closed form. The fine soils' open tubes ran more than a year: in silt the band takes that long to reach its height.

**Typical rises by class.**
- Silin-Bekchurin 1958 (via an NPTEL groundwater lecture, secondary): coarse sand 2–5 cm; sand 12–35 cm; fine sand
  35–70 cm; silt 70–150 cm; clay 2–4 m and more.
- Fetter, 3rd ed. p. 182 (secondary): "100 cm in fine-grained sand up to 750 cm in fine silt"; a WMU column study (Salim
  2016, MSc thesis) measured about 13.5 cm for 0.35–0.7 mm sand and ≥ 310 cm for silt.
- Freeze & Cherry 1979 §2.6 (at source): qualitative only — finer soils hold thicker tension-saturated zones.
- **Loam:** no measured rise by the loam class was found; Lane & Washburn's finest (a flood-plain silt, D10 0.006 mm) is the
  nearest measured soil, and Silin-Bekchurin's silt and clay rows bracket it. Lu & Likos 2004 §4 and Fredlund & Rahardjo
  1993 (which may tabulate it) were not read.

**For the game (computed, Earth's g, 20 °C, the active rise as the damp band and the passive as the visibly wet band):**
sand (D10 0.2 mm) 0.20 / 0.28 m; fine sand (D10 0.06 mm) 0.68 / 1.06 m; silt (D10 0.006 mm) 1.80 / 3.59 m — each
× (g_Earth/g) × σ(T)/σ(20 °C) on another body. Or, as a law in the body's own units: **h = 2σ(T)/(ρ_w·g·k·e·D10)** with
the geometric factor k (pore radius over e·D10) a NAMED Earth calibration from Lane & Washburn's active rises (0.46–1.24,
mean 0.74); k is a property of the packing, not of gravity, so it carries to any body. The game must hold D10 and e per
cell (the substance laws' grain; e from item 6's porosity, e = n/(1 − n)). **Verdict: Jurin's law + one named geometric
calibration; the band width is h over the ground's slope (`wetness_sources.md` §5b).**

## 6. The rocks' effective porosity

**Sources.**
- **Freeze, R. A. & Cherry, J. A. (1979).** *Groundwater.* Prentice-Hall. **Read.** At source (the Groundwater Project's
  free edition): **Table 2.4, "Range of Values of Porosity"**, n (%), p. 37, "based in part on data summarized by Davis
  (1969)". Specific yield, p. 61: "The usual range of Sy is 0.01–0.30." The table does not separate total and effective.
- **Morris, D. A. & Johnson, A. I. (1967).** *Summary of hydrologic and physical properties of rock and soil materials, as
  analyzed by the Hydrologic Laboratory of the U.S. Geological Survey 1948–60.* USGS Water-Supply Paper 1839-D.
  **Read.** At source (Table 2 re-checked here from the text: weathered granite 34.3–56.6 %, mean 45, n = 8; weathered
  gabbro 41.7–45.0 %, mean 43, n = 4; basalt 3.0–35.0 %, mean 17, n = 94). Laboratory cores, biased to aquifer materials;
  "The laboratory tests, in general, reflect the low permeability of the rock matrix but not the influence of joints or
  weathering", "especially true of the finer textured igneous rocks, such as basalt".
- **Manger, G. E. (1963).** *Porosity and bulk density of sedimentary rocks.* USGS Bulletin 1144-E. **Read.** At source.
  More than 900 entries by formation, no overall means of its own; quotes Barrell 1914's averages (shale 8.2 %, sandstone
  14.8 %, limestone 5.3 %, all sedimentary rocks 8.5 %), noting shale's "may be low" (Athy's shales 8.8 % at 1 000–5 000 ft;
  Hedberg's Tertiary shale 19.8 %). It defines TOTAL porosity (all voids) and APPARENT porosity, "otherwise called effective
  or net porosity" (connected voids only): the differences recorded are "usually small", often smaller than the error of
  the bulk-volume method.
- Total against effective, one table (secondary): Enviro Wiki, *Groundwater Flow and Solute Transport*, Table 1 (citing
  Domenico & Schwartz 1997, McWhorter & Sunada 1977, Freeze & Cherry 1979), reproduced by the Groundwater Project (2020).
- Schön, J. H., *Physical Properties of Rocks* (2011/2015): not read (no open copy).

| Kind | Freeze & Cherry Table 2.4, n | Morris & Johnson 1967, lab n: range, mean (n samples) | Other | Representative (our pick, its source) |
|---|---|---|---|---|
| Basalt | fractured basalt 5–50 % | 3.0–35.0 %, mean 17 % (94) — matrix only | — | **0.17** (M&J mean); fractured/vesicular up to 0.5 (F&C) |
| Granite (fresh) | dense crystalline 0–5 %; fractured crystalline 0–10 % | — | — | **0–0.05** (F&C); no single mean found |
| Sandstone | 5–30 % | fine 13.7–49.3 %, mean 33 % (55); medium 29.7–43.6 %, mean 37 % | Barrell 1914: 14.8 % (via Manger) | **0.33** near-surface (M&J); 0.15 buried (Barrell) |
| Limestone | limestone/dolomite 0–20 %; karst 5–50 % | 6.6–55.7 %, mean 30 % (74); dolomite 19.1–32.7 %, mean 26 % | Barrell 1914: 5.3 % | **0.05–0.30** — the sources disagree by a factor of six (M&J's are aquifer cores) |
| Shale | 0–10 % | 1.4–9.7 %, mean 6 % (20) | Barrell 1914: 8.2 % | **0.06** (M&J mean) |
| Weathered rock face | — | weathered granite 34.3–56.6 %, mean 45 % (8); weathered gabbro 41.7–45.0 %, mean 43 % (4) | Enviro Wiki: weathered granite 0.34–0.57 total | **0.45** (M&J weathered granite) |
| Gravel / shingle (deposit) | gravel 25–40 % | fine 25.1–38.5 %, mean 34 %; medium 23.7–44.1 %, 32 %; coarse 23.8–36.5 %, 28 % (specific yield 21–28 %) | effective 0.13–0.44 (Enviro Wiki) | **0.28–0.34** by gravel size (M&J) |
| (Sand, for the beach) | 25–50 % | fine 26.0–53.3 %, mean 43 %; medium 28.5–48.9 %, 39 %; coarse 30.9–46.4 %, 39 % | effective coarse 0.18–0.43, fine 0.01–0.46 | **0.39–0.43** (M&J) |

**Effective against total.** For rock samples Manger finds the two "usually small" apart; separate effective porosities
for basalt, granite and shale were not found at source. For unconsolidated deposits the specific yield (the share that
drains) is the conservative effective value: gravel 21–28 %, sand 30–33 % (M&J means). **Verdict: the porosity per kind is
a set of named Earth readings with wide ranges; it is a property of what the rock IS and reads nothing the game lacks.
For Lagarde's form (7a) his own remap is P = n/0.5.**

**Lagarde's darkening with these porosities, against the law and the measurements (computed).** Factor = 1 − 0.8·min(1,
n/0.5): basalt 0.17 → 0.73; fresh granite 0.03 → 0.95; sandstone 0.33 → 0.47; limestone 0.05 / 0.30 → 0.92 / 0.52;
shale 0.06 → 0.90; weathered face 0.45 → 0.28; gravel 0.31 → 0.50; sand 0.41 → 0.34. Against them, Lekner & Dorf (7b)
gives 0.63–0.72 for albedos 0.12–0.6 whatever the porosity, and the measured natural sands (7c) 0.50 (Ångström's sand,
Crandon), 0.63 (RSMAS), 0.89 (ooids), 0.65 (rough volcanic grains), ≈ 1.0 (shiny black sand). Lagarde's 0.2 floor makes the
porous kinds darker when wet than any measured sand.

## 7. The wet look

### 7a. Lagarde 2013: the model as he states it

**Citations.** Lagarde, S. (2013). *Water drop 2b – Dynamic rain and its effects* (seblagarde.wordpress.com, 2013-01-03);
*Water drop 3a – Physically based wet surfaces* (2013-03-19); *Water drop 3b – Physically based wet surfaces* (2013-04-14,
"Version 1.3 – Living blog"). The rain work of Dontnod's *Remember Me*. **Read.** All three posts at source.

**The old form (2b), from Nakamae et al.'s drive-simulator model** (Nakamae, Kaneda, Okamoto & Nishita 1990, *A lighting
model aiming at drive simulators*, SIGGRAPH; they "use a factor between 0.1 and 0.3 to attenuate the diffuse albedo and a
factor of 5 to 10 to boost the specular", eye-calibrated):

```
Diffuse *= lerp(1.0, 0.3, WetLevel);
Gloss    = min(Gloss * lerp(1.0, 2.5, WetLevel), 1.0);   // "Not the same boost factor than the paper"
```

**The physically based form (3b, "With a porosity scalar"):**

```
float factor = lerp(1, 0.2, Porosity);                    // the diffuse darkening
Diffuse *= lerp(1.0, factor, WetLevel);                   // attenuate the diffuse
Gloss    = lerp(1.0, Gloss, lerp(1, factor, 0.5 * WetLevel));   // blend toward water's gloss (1.0)
```

- **Porosity** is a 0–1 texture: "The meaning of the porosity parameter here is not really physical as we are not using any
  porous BRDF. This is instead the strength of the factor we want to apply to the dry albedo." And: "If more physical
  porosity is required … a simple remaping from 0 .. 1 to 0 .. 0.5 (50% porosity) could be sufficient" — i.e. his 1.0 is a
  physical (open) porosity of 0.5.
- **0.2** is "chosen base on the range found in the database [8] [Gu et al. 2006, *Time-varying surface appearance*: the
  wet/dry diffuse factors 0.2–1.0] and on the choice of 0.3 in [2] [Nakamae]". Sun et al. 2007 (*Time-varying BRDFs*) gave
  0.38–1.
- **The gloss:** water is smooth (gloss 1.0); the darkening factor is reused as the blend weight toward it; "I use a factor of
  0.5 on WetLevel to limit the specular boost. This is rather empirical as I couldn't extract a good specular factor from the
  databases." At WetLevel 1 the gloss is `lerp(1, Gloss, factor)`, i.e. the rough share shrinks by the darkening factor.
- **The specular colour (F0)** is left unchanged on a wet surface: "The change in specular color (i.e the index of
  refraction) induce by the water saturation is not visible enough in game to be take into account (we go from 0.04 for
  common dielectric to 0.02 for water)."
- **Metals and smooth surfaces** do not darken: `factor = lerp(1, 0.2, (1 - Metalness) * Porosity)`; without a porosity
  map, porosity from the gloss, `saturate(((1-Gloss) - 0.5) / 0.4)` (his gloss convention, 1 = smooth).
- **The water film and puddles** (2b, reused in 3b): with `AccumulatedWater` 0–1,
  `Gloss = lerp(Gloss, 1.0, AccumulatedWater)`, `Specular = lerp(Specular, 0.02, AccumulatedWater)` ("Water F0 specular is
  0.02 (based on IOR of 1.33)"), `N = lerp(N, float3(0,0,1), AccumulatedWater)` — a thin film keeps the surface's normals
  (a disturbed reflection), a deep one is flat (a mirror). His region types after Nakamae: wet (type 2, the darkening and
  gloss), drenched with a thin film (type 3), puddle (type 4, water's own BRDF).
- **Drying:** the wet specular disappears faster than the wet diffuse (Gu et al.: the specular falls exponentially); the
  drying starts at the wet region's edges.
- **Open porosity** (3a, quoting Mérillou et al. 2000 and Hnat): ceramic tiles 35 %, a concrete pot 25 %, limestone
  30–45 %, sand 25 %; clay 40–50 %, chalk 30–40 % — "you can found different range depends on the sources" (item 6 gives
  the compiled ranges).

**Verdict:** the form is a lerp with three named numbers (0.2, 0.5, the 0..0.5 remap) fitted by eye to two photographic
databases; it reads porosity and the wet level. It is the asked form; item 7b is the published law under it.

### 7b. Lekner & Dorf 1988: the darkening as a law

**Citation.** Lekner, J. & Dorf, M. C. (1988). Why some things are darker when wet. *Applied Optics* 27(7), 1278–1280.
doi:10.1364/AO.27.001278. Extends Ångström, A. (1925), The albedo of various surfaces of ground, *Geogr. Ann.* 7, 323–342.
**Read.** At source (the authors' PDF). It is Lagarde's reference [3], whose curve he reads ("dry worn asphalt … 0.12 albedo
… factor of 0.68 … wet value of 0.08"; "for very low albedo (< 0.039), the curve goes above 1.0").

**The law.** A rough surface (randomly oriented specular facets) under a thin liquid film; a_d the share of light the dry
surface absorbs (dry albedo 1 − a_d):
- **A = (1 − R_l)·a_w / (1 − p·(1 − a_w))** (eq. 1), the total absorbed share when wet; **wet albedo = 1 − A**.
- **R_l = ((n_l − 1)/(n_l + 1))²**, the liquid's surface reflectance at normal light (water 0.020).
- **p = 1 − (1/n_l²)·(1 − R̄(n_l))** (eq. 9), the share of the surface's Lambertian light the film's top sends back down
  (total internal reflection plus Fresnel); R̄ is the reflectance averaged over isotropic light, R̄(n) = ∫₀¹ R(x, n) dx,
  x = sin²θ. Water: p = 0.475 (Ångström's cruder 1 − 1/n² gives 0.437).
- **a_w/a_d = (1 − a_d)·(1 − R̄(n_r/n_l))/(1 − R̄(n_r)) + a_d** (eq. 11): the facets absorb more under water because the
  index contrast falls; n_r the mineral's index (they plot n_r = 2; "most minerals have refractive indices within" 1.5–2.5).
- **Computed** (our numerical R̄; reproduces their p = 0.475 and 0.437), water n_l = 1.333, n_r = 2:

| Dry albedo | 0.028 | 0.039 | 0.063 | 0.12 | 0.182 | 0.235 | 0.30 | 0.43 | 0.585 | 0.80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wet albedo | 0.034 | 0.039 | 0.051 | 0.081 | 0.115 | 0.147 | 0.188 | 0.282 | 0.418 | 0.667 |
| Wet/dry | 1.21 | 1.00 | 0.81 | 0.67 | 0.63 | 0.63 | 0.63 | 0.66 | 0.71 | 0.83 |

  With n_r = 1.6 the wet albedos change by under 0.003. **The darkening is strongest at middling albedos (×0.63 at
  0.15–0.35), weaker at both ends, and a surface darker than 0.039 brightens** (the film's own 0.02 reflection).
- Per channel it reads only the dry albedo and two refractive indices; the game's law colours are its input. **Applied to
  the rows (computed, per channel, n_r = 2):** the Gulf-coast sand [0.235, 0.198, 0.137] → [0.147, 0.125, 0.090]; the
  weathered rock face [0.198, 0.171, 0.142] → [0.125, 0.109, 0.092]; the black sand [0.040, 0.038, 0.038] → [0.040, 0.039,
  0.039] (no visible change); the carbonate candidate [0.600, 0.575, 0.530] → [0.433, 0.409, 0.369].
- **Their own scope:** Ångström's theory "would seem to apply best to rough solid surfaces, such as blackboards, asphalt,
  or concrete. The TBM theory [Twomey, Bohren & Mergenthaler 1986, *Appl. Opt.* 25, 431–437], based on the idea of enhanced
  forward scattering when the interstitial space in the medium is filled with liquid, would seem to apply best to finely
  divided media, such as sand." Ångström's measured pairs (their §IV): sand 0.182 → 0.091; black mould 0.141 → 0.084.

### 7c. Zhang & Voss 2006: the measured test on sands

**Citation.** Zhang, H. & Voss, K. J. (2006). Bidirectional reflectance study on dry, wet, and submerged particulate
layers: effects of pore liquid refractive index and translucent particle concentrations. *Applied Optics* 45(34),
8753–8763. doi:10.1364/AO.45.008753. **Read.** At source (the author's PDF). Lagarde's reference [17].

- BRDF meter at 475, 570 and 657 nm, 0–65° incidence, 107 view directions; directional albedo integrated; only 657 nm
  reported ("most particulate samples … show a very weak, or no, color dependence in the visible range"). Samples rinsed and
  bleached; "wet" = water added until bubbles stop, the surplus blotted off ("any extra water left on the surface caused a
  strong specular peak").
- **Measured dry → wet albedo at normal incidence (read off their Figs. 2–3):** Bahamas ooid sand 0.58 → 0.52 (wetting
  "decreases the albedo only by approximately 10 %"); Crandon Park beach, Miami, 0.25–0.5 mm, 36 % translucent grains,
  0.28 → 0.14; RSMAS beach, 0.43 → 0.27; Hawaiian volcanic beach sand 0.028 → 0.018 ("decreased the dry albedos by 35 %");
  a shiny black silica sand ≈ no change.
- **Their conclusion:** "the wetting effect cannot simply be described by either the LD or TBM models"; two more inputs
  matter — **the share of translucent (quartz-like) grains** ("the more translucent particles in a particulate layer, the
  brighter it is when dry, and the darker it is when wet") and **the grains' surface roughness** ("low albedo particles
  with a rough surface tend to have a larger wetting effect"). Against Lekner & Dorf (n_particle 1.6, n_medium 1.33, their
  Fig. 8): the translucent beach sands agree; the opaque carbonate sediments darken less than predicted.
- **Against the computed law (7b):** Crandon 0.28 → measured 0.14, law 0.175; RSMAS 0.43 → 0.27, law 0.282; ooid 0.58 →
  0.52, law 0.418; Ångström's sand 0.182 → 0.091, law 0.115; volcanic 0.028 → 0.018, law 0.034. The law is right in kind and
  within about a third for mid-albedo sands, wrong for opaque smooth grains (ooids) and for rough black grains.

**Verdict for the game (our reading).** For a WET surface (no film): Lekner & Dorf's law reads only the law colour and two
refractive indices (water's 1.333 and a mineral's ~1.5–2.0, published ranges) — no knob — and reproduces Lagarde's own
numbers, so it can stand where Lagarde's `lerp(1, 0.2, porosity)` stands; the measured sands say it is a first law, with
translucent-grain share and grain roughness owed (Zhang & Voss). Lagarde's porosity form instead needs the porosity
(item 6) and his eye-fitted 0.2. For a FILM (swash, stream beds) and puddles, his 2b/3b rule — gloss to water's, F0 to
0.02, the normal from the surface's toward the flat with the film's depth — is the geometry of the water layer, not a
fit, and the water's own optics (the sea's drawing, B109) may carry it.

---

## Recommendation: what each answer gives the shore

1. **Law colours (item 1e's table).** Bog moss, fresh: [0.053, 0.045, 0.009], Y 0.045 (dried: [0.149, 0.103, 0.046],
   Y 0.111). Black basaltic sand: [0.040, 0.038, 0.038], Y 0.039. Carbonate sand: no measured fold — the candidate
   [0.600, 0.575, 0.530], Y 0.579 is an inference awaiting the owner or a measured spectrum. Shingle: the source rock's row.
2. **The carbonate beach's factory** by the sea's temperature: the reef factory where the yearly minimum SST ≥ 18 °C and the
   summer SST ≥ 24 °C (≤ 30.5 °C), SSS 30–40 psu; cool-water shell carbonate at SST 0–28 °C. Its share against terrigenous
   sand has no law.
3. **The beach's lithic grains take their source's rock** (first-cycle sand keeps the source signal), the source being the
   drainage and the coast that feed it, with the source climate's weathering and the waves' sorting as the modifiers.
4. **Shingle where the supply is gravel** (≥ 2 mm; sandy behaviour above ~25–40 % sand); no wave-energy threshold; Sunamura's
   face slope is not shown valid for gravel.
5. **The capillary band:** h = 2σ(T)/(ρ_w·g·k·e·D10), k a named Lane & Washburn calibration (0.46–1.24, mean 0.74);
   σ(T) by IAPWS; scales as 1/g.
6. **Porosity per rock kind:** basalt 0.17, fresh granite 0–0.05, sandstone 0.33 (near-surface), limestone 0.05–0.30,
   shale 0.06, weathered face 0.45, gravel 0.28–0.34, sand 0.39–0.43 (Freeze & Cherry; Morris & Johnson; Manger).
7. **The wet look:** Lagarde's `factor = lerp(1, 0.2, porosity)`, gloss toward water's by the factor at half the wet level,
   F0 kept (0.04 → 0.02 ignored), the film's gloss 1, F0 0.02 and flattening normal; the law under it is Lekner & Dorf's
   (dry albedo + two refractive indices; ×0.63 at middling albedos, no change below 0.039), tested by Zhang & Voss — right
   in kind for translucent sands, too strong for opaque ooids, owed the translucent share and grain roughness.

**The named Earth calibrations and readings introduced here:**

| Constant | Value | Source |
|---|---|---|
| Reef factory, persistence | yearly minimum SST 18 °C | Kleypas et al. 1999, via Laugié et al. 2019 |
| Reef factory, production | summer SST 24 °C; maximum 30.5 °C | Laugié et al. 2019 |
| Sand share for sandy behaviour | 30–40 % (25 % secondary) | Defra/EA FD1923 summary |
| Pore radius over e·D10 | 0.46–1.24, mean 0.74 (active rise) | Lane & Washburn 1946, read through Jurin (computed) |
| Water's surface tension | IAPWS R1-76(2014) | a property of water, not a fit |
| Porosity by rock kind | the item 6 table | Freeze & Cherry 1979; Morris & Johnson 1967; Manger 1963 |
| Mineral refractive index (wetting law) | 1.5–2.5 (Lekner & Dorf use 2.0) | Lekner & Dorf 1988 |
| Lagarde's darkening floor and gloss weight | 0.2; 0.5 | Lagarde 2013, eye-fitted to Gu et al. 2006 and Nakamae 1990 |

---

## What could not be found or read

- **A measured spectrum of a natural, dry carbonate (coral, shell, ooid) beach sand.** None in splib07a, ECOSTRESS, EcoSIS
  or SSHADE; RELAB unreachable on 2026-11-09 (the PDS Geosciences RELAB pages "webpage unavailable"). Only biogenic
  aragonite powder (splib07a) and single-band albedos (Zhang & Voss 2006).
- **A measured spectrum of beach shingle or gravel**: none (as for scree in the 2026-11-03 table).
- **Wet-ground mosses other than *Sphagnum*** (fen brown mosses): no open spectra found; ORNL DAAC ABoVE 1980 not checked.
- **The carbonate share of a beach sand** as a law of temperature or terrigenous supply: none exists in the sources read.
- **Lees 1975's diagram boundaries and their temperature statistic**; Kleypas 1999's exact statistic and dataset: not read.
- **Sunamura 1984's calibration grain range**: not found; Sunamura 1984, Komar & McDougal 1994, Bujan et al. 2019 (full
  text) and Poate et al. 2016 not read.
- **A quantitative law deciding gravel against sand** on a coast; Carter & Orford 1993 and Mason & Coates 2001 not read.
- **Capillary rise by the loam class**; Lu & Likos 2004, Fredlund & Rahardjo 1993, Terzaghi & Peck 1948 not read; the two
  pore-radius conventions (Fetter's radius 0.2·D10, Holtz & Kovacs's diameter 0.2·D10) only secondary.
- **Separate effective porosities for basalt, granite and shale**; Schön's *Physical Properties of Rocks* not read.
- **Dickinson's QFL field boundaries**; Garzanti 2016; the climate-to-feldspar-loss transfer as a number.
- Abstract only: Bryant & Baird 2003, Harris et al. 2005, Kleypas et al. 1999, James 1997, Moberly et al. 1965, Dickinson &
  Suczek 1979, Garzanti et al. 2015, Morrone et al. 2017, van de Kamp 2010, Halfar et al. 2004/2006, Orford et al. 2002,
  Buscombe & Masselink 2006. Secondary only: Guan et al. 2015's table of Kleypas's limits, Guinotte et al. 2003, the
  Silin-Bekchurin and Fetter capillary tables, Enviro Wiki's effective porosities.
- Not read at all: Vogelmann & Moss 1993; Souchon et al. 2011; Mandon et al. 2022; Nelson et al. (the Unger data's paper).
