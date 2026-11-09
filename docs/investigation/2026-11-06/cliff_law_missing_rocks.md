# The cliff law's missing rocks (ruling B192)

Read-only literature study, 2026-11-06, following `cliff_law_sources.md` (same day), which it does not repeat. It looks for
landscape-scale back-calculations of rock-mass cohesion `c` and friction angle `φ` for the rocks that report left without a
calibration. "Landscape-scale" here means a Culmann or similar limit-equilibrium fit, or a relief-against-slope envelope from
which `c` and `φ` can be read. The rocks are basalt and other volcanic rock, limestone, marble, gneiss and schist, quartzite,
granite, and rock salt.

The law is the one in that report: `H_c(β) = 4c·sin β·cos φ / (ρg[1 − cos(β − φ)])`.

**Marks.**
- **[S]** read at source (full text).
- **[Sa]** the abstract read at source (the publisher, a repository record, or OpenAlex).
- **[2]** secondary: a search summary, a citing paper, or a snippet.
- **[A]** my own arithmetic on the published equation.

Many publisher pages (Wiley, GeoScienceWorld, ScienceDirect, HAL, Deep Blue) refused automated access. Several key papers
were read only at the abstract. Each such case is named below.

---

## 1. Granite and other granitoids

**The one landscape fit found: Wang, Liu & Sun 2021 [S].** *Remote Sensing* 13(5):938, doi:10.3390/rs13050938.
- **Place.** The "Wolong (WL) area of Tibet", along the Yarlung Tsangpo in southern Tibet. The rock is "mainly diorite and
  granite with a small component of gneiss".
- **Data.** The authors mapped 235 rockfall scars, plus 109 deposits, from 2017 helicopter imagery and a 10 m DEM.
  - Scar relief is mostly 40–130 m.
  - Scar slopes are mostly steeper than 45°.
  - Scar areas are under 9 000 m², with a mean of 5 217 m².
- **Method.** Schmidt & Montgomery's Culmann equation. An optimisation fits the upper and lower envelopes of relief against
  slope angle.
- **Result.**
  - Upper envelope: **c = 270 kPa, φ = 23°**. The authors read it as the rock mass's maximum strength.
  - Lower envelope: c = 28 kPa, φ = 23°. The text prints "28 Pa". The paper's own Table 1 gives 35.5 m at 46°, which only
    28 kPa fits [A], so "28 Pa" is a typo.
  - The validation half (118 scars) gives 230 kPa and 28 kPa, both at φ = 22°.
- **Unit weight.** Not stated in the text read. The paper's Table 1 implies γ ≈ 26.3 kN/m³ [A].
- **Worked heights [A]** for c 270 kPa, φ 23°, γ 26.25 kN/m³:

  | Slope | 30° | 35° | 45° | 60° | 90° |
  |---|---:|---:|---:|---:|---:|
  | H_c | 2 545 m | 996 m | 368 m | 163 m | 62 m |

- **Caveats.**
  - The envelope is drawn over failed rockfall scars, not over whole ridge-to-valley hillslopes.
  - No slope under 45° constrains it, so φ = 23° comes only from the curve's shape over steep, short faces.
- **Confidence.** [S].

**SE Tibet: Wang, Clague, Crosta, Sun, Stead, Qi & Zhang 2021 [2].** *Eng. Geol.* 292:106281,
doi:10.1016/j.enggeo.2021.106281.
- The study covers 294 large bedrock landslides, mapped on 10 m lidar in the Langxian, Lulang and Tongmai regions.
- A Culmann back-calculation gives "rock mass strengths ranging from 60 to 770 kPa".
- More landslides occur on the stronger hillslopes, which the authors attribute to uplift and incision.
- Not read: the lithology of each region, φ, and the fits themselves. The full text was not reachable.

**Longmen Shan: Gallen, Clark & Godt 2015 [Sa].** *Geology* 43:11–14, doi:10.1130/G36080.1.
- Fifteen geologic map units of the range. φ was **prescribed at 30°**, and **c = 70–107 kPa** came from inverting coseismic
  (Wenchuan) landslides through Newmark.
- The units differ "by less than a factor of two", and "climatic and tectonic factors overwhelm lithologic differences".
- Not read: the value and lithology of each unit. The paper and its data repository were not reachable.
- This is not a relief envelope: φ is fixed by hand.

**Denali: Ward, Anderson & Haeussler 2012 [Sa].** *JGR-ES* 117 (article 2011JF002068), doi:10.1029/2011JF002068.
- Intact granite plutons (Denali, Kichatna) carry **2 500–5 000 m** of local relief. Fractured flysch nearby carries
  1 000–1 500 m.
- Steep granite walls are kept by slabs detaching along sheeting joints.

**A bound from one wall [A].** El Capitan rises about **900 m** from the valley floor (USGS image caption [2]).
- Culmann needs c ≥ **2.5–3.4 MPa** at φ 30° (for β 80–90°, γ 26 kN/m³), and ≥ 1.8–2.7 MPa at φ 40°.
- Massive granite therefore stands about ten times above the Wolong envelope (270 kPa). This fits DiBiase 2018's 3× cohesion
  between fracture densities, and Neely 2019's 49° and 57°, both in the earlier report.
- One (H, β) point is a bound, not a fit.

**Searched, no landscape c and φ found:**
- Yosemite and the Sierra Nevada. Moore et al. 2009 (*ESPL*, doi:10.1002/esp.1821 [Sa]) relate the retreat of 40
  cliffs to their slope mass rating; they give no c or φ.
- Hong Kong. GEO reports are site back-analyses of weathered rock.
- Corsica.

---

## 2. Basalt and other volcanic rock

**Earth: nothing found.** Hawaii, the Columbia River basalts, Iceland, the Deccan, the Faroes and the Canary Islands were
searched.

What exists instead are engineering estimates from a field GSI through Hoek–Brown. That route the earlier report found to need
a GSI knob. The three studies, values not read:
- Okubo 2004, Hilina slump, *JVGR* 138:43–76, doi:10.1016/j.jvolgeores.2004.06.006.
- del Potro & Hürlimann 2008, Tenerife, *Eng. Geol.* 98:1–17, doi:10.1016/j.enggeo.2007.11.007.
- Stromboli and Mount Rainier datasets.

**Mars, beyond Bigot-Cormier & Montgomery 2007** (0.7–2.3 MPa, 8–10°):
- **Imre 2004 [Sa].** *Planet. Space Sci.* 52(14):1303–1319, doi:10.1016/j.pss.2004.09.001.
  - The north wall of eastern Candor Chasma.
  - A distinct-element model fitted to the wall's present shape plus a denudation history.
  - Result: **c = 1.6 ± 0.2 MPa, φ = 22 ± 2°**, UCS 5.0 ± 0.7 MPa, Brazilian tensile strength 1.6 ± 0.2 MPa,
    ρ ≈ 2 200 ± 500 kg/m³.
  - The author favours columnar-jointed basalt.
  - Heights [A] at g 3.72 m/s²: 16 km at 35°, 6.4 km at 45°.
- **Schultz 2002 [2].** *GRL* 29(19), doi:10.1029/2002GL015728. Wall rock RMR 50–65, inverted from MOLA slope height and
  angle.
- **Crosta, Utili, De Blasio & Castellanza 2014.** *EPSL* 388:329–342, doi:10.1016/j.epsl.2013.11.053. Limit analysis and
  finite elements on MOLA walls. The abstract says the rock-mass properties are "more similar to their earth equivalents …
  than previously supposed". Numbers not read.

---

## 3. Limestone and carbonate

**Egremni, Lefkada: Kallimogiannis, Saroglou, Zekkos & Manousakis 2019 [S].** *2nd Int. Conf. Natural Hazards &
Infrastructure*, Chania. No DOI.
- **Rock.** One coseismic landslide (2015 Mw 6.5, more than 60 000 m³) in "disintegrated and highly tectonized limestone"
  (Paxos-zone breccia and mylonite).
- **Geometry.** The whole slope is **195 m high at 47° mean**. The landslide's mean depth is 5.8 m.
- **Method.** Pseudo-static 2D and 3D limit equilibrium at F = 1, with k_h 0.35 g and γ 22 kN/m³, read against pre- and
  post-event surfaces. The result is a c–φ curve.
- **Result.** Field φ of 35–45° gives **c = 50–75 kPa**, stated as an upper limit.
- **Confidence.** [S] for this one slope.
- **Check [A].** The whole slope standing statically needs c ≥ 39 kPa at φ 35°, or ≥ 74 kPa at φ 30° (γ 22 kN/m³).
  - At 50–75 kPa and φ 35°: H_c(47°) = 249–374 m.
  - At φ 45°, H_c(47°) runs to kilometres.

**Egremni, many landslides: Gong, Zekkos, Clark & Kirschbaum 2021 [Sa].** *Geo-Extreme 2021*, ASCE GSP 329:405–414,
doi:10.1061/9780784483695.040.
- 68 landslides over about 1 km², by pseudo-3D Newmark.
- Strengths range 10–300 kPa. The regional envelope is **c = 6 kPa, φ = 53°** for "highly fractured limestones".

**Medwedeff, Clark & Zekkos 2025 [2].** *JGR-ES* 130, e2023JF007471, doi:10.1029/2023JF007471.
- Lefkada reference model: c = 7 ± 2 kPa, φ = 55 ± 2°.
- The abstract [Sa] says the values are low for rock and that they are not a relief envelope.

**What the near-surface envelopes cannot do [A].** At φ 53–55°, every slope below 53° stands at any height. These are envelopes
of shallow (metres-deep) failures at low normal stress. Used as a Culmann relief limit, they would put no limit on relief.

**Grenoble limestone cliffs: Hantz & Frayssines 2009 [S]** (conference paper, isterre.fr).
- Rock-bridge cohesion of 4–10 MPa, against laboratory values of 23 MPa and 54°.
- This is the scale of a compartment (24–117 m³), not a landscape.

**Searched, nothing found:** karst gorges, the Three Gorges, the Dolomites, the Northern Calcareous Alps, the Grand Canyon.

---

## 4. Marble

**Nothing found.** Taroko, the Apuan Alps and Carrara return only quarry and cavern back-analyses.

The nearest item is Selby 1982, *ESPL* 7, doi:10.1002/esp.3290070509 [Sa]. Namib inselbergs of schist, gneiss,
granite and **marble** stand in strength equilibrium with their RMS rating. That is a rating and an angle, with no c or φ;
the values were not read.

---

## 5. Gneiss and schist

**No relief envelope specific to these rocks was found.** What exists:

- **Jeandet, Steer, Lague & Davy 2019 [Sa].** *GRL* 46:4258–4266, doi:10.1029/2019GL082351.
  - Mohr–Coulomb plus a relief constraint, fitted to coseismic landslide-size distributions.
  - The events are Chi-Chi, Wenchuan, Niigata and Gorkha [2]. Gorkha is High-Himalayan gneiss and schist.
  - All events together give **c 10–35 kPa, φ 20–45°**. The value per event was not read.
- **Medwedeff et al. 2025 [2]**, Melamchi Valley, Nepal, by 2D back-analysis of individual landslides.
  - Along a Himalayan profile, φ rises from under 35° to 49° with distance from the range front, and c rises from 5 kPa.
  - That the profile is Melamchi is a search snippet, not confirmed.
- **Medwedeff et al. 2022 [2].** *JGR-ES* 127, doi:10.1029/2021JF006240. GSI and shear-wave velocity in central Nepal.
  Strength follows weathering "rather than the mineral and textural differences between the metamorphic lithologies".
- **Clarke & Burbank 2011 [S]** (*JGR* 116:F04009, doi:10.1029/2011JF001987) and 2010.
  - Fiordland granite and gneiss and Southern Alps schist share a modal slope of **~32°**.
  - Intact granites run about 100–200+ MPa; schists are typically under 50 MPa.
- **Korup 2008 [S].** *GRL* 35:L11402, doi:10.1029/2008GL034157.
  - New Zealand greywacke and schist ranges share a modal gradient **S ≈ 0.78 (38°)** on a 25 m DEM.
  - Fiordland granites and gneisses read "slightly higher". The values are only in a figure.
  - Korup reads the mode as φ with c ≈ 0, citing very weak greywacke at φ 48° and c 0.
- **Burbank et al. 1996** (*Nature* 379:505, doi:10.1038/379505a0): Nanga Parbat gneiss holds about 32° [2].
- **Korup & Weidinger 2011 [Sa].** *GSL Spec. Publ.* 353, doi:10.1144/SP353.12. Modal slope stays the same per rock type on
  both sides of the Main Central Thrust; the values were not read.
- **Norwegian fjords.** Only single-slope numerical back-analyses were found, for Tjellefonna and Tafjord, through
  Hoek–Brown at GSI 70.

---

## 6. Quartzite

**Nothing found.** The Cape Fold Belt, the Appalachians and the Scottish Highlands were searched.

Moon & Selby 1983 (*Geogr. Ann.* 65A:135–145, doi:10.1080/04353676.1983.11880080 [2]) give strength-equilibrium scarps in
southern Africa: an RMS rating against slope, with no c or φ.

---

## 7. Rock salt

**No c or φ, and the law may be the wrong one.** Salt landscapes are set by creep and dissolution.

- **Gutiérrez, Ilyati & Zarei 2025 [Sa].** *Geomorphology*, doi:10.1016/j.geomorph.2025.109859.
  - The Jahani extrusion: about 70 km² with 900 m of local relief.
  - The Firuzabad River cut a **6 km long, more than 400 m high salt escarpment**, "likely the largest on Earth".
  - It is governed by salt flow against undermining, rockfall and dissolution. The slope angle is not stated.
- **Bruthans et al.**, *Geomorphology* (online 2008; doi:10.1016/j.geomorph.2008.12.006 [2]): bare rock salt forms the steepest faces, over about
  50°.
- **Effective viscosity.** Extrusion models put salt diapirs at about 10¹⁷–10²¹ Pa·s (Mukherjee et al., Namakdan and Hormuz
  [2]). A frictional cliff law applies to salt only over short times.

---

## 8. Compilations and regional studies checked

| Source | What it holds | Mark |
|---|---|---|
| Schmidt & Montgomery 1995 / Schmidt 1994 | only the two sedimentary cases (the earlier report) | [S] earlier |
| Montgomery 2001; Montgomery & Brandon 2002 | thresholds 28–32° and 40°, R_c 1 500 m; no lithology c/φ | [S] earlier |
| Burbank 1996 | ~32° in gneiss; no c/φ | [2] |
| Townsend, Gallen & Clark 2020; Townsend et al. 2021 | clastic rocks only (3–60 kPa, 24–44°) | [Sa] |
| Gallen et al. 2015 | 70–107 kPa at a fixed 30°, 15 units | [Sa] |
| Jeandet et al. 2019 | 10–35 kPa, 20–45°, four earthquakes | [Sa] |
| Medwedeff et al. 2020, *EPSL* 116203 | **assumes** 30° and 12 kPa (γ 15.7 kN/m³); not a calibration | [S] |
| Alberti et al. 2022, *Nat. Commun.* 13:6049 | Oregon, 7 330 landslides; c rises with depth (means 0.8 / 4.9 / 25 kPa for < 1, 1–10, ≥ 10 m); no lithology split | [S] |
| Korup 2008; Clarke & Burbank 2010–11; Liu et al. 2021 (*Front. Earth Sci.*, doi:10.3389/feart.2021.684365) | modal or threshold angles (32–38°; 82 % of SE Tibet slopes at 30 ± 5° across six basins of different lithology) | [S] / [Sa] |
| Blöthe, Korup & Schwanghart 2015 (doi:10.1130/G36527.1) | excess topography above a chosen threshold angle; no c/φ | [Sa] |
| Selby 1980/82; Moon & Selby 1983; Abrahams & Parsons 1987 (268 slopes); Augustinus 1992/95; Moore et al. 2009 | RMS or SMR against slope angle or retreat rate; no c/φ | [Sa] / [2] |
| Kühni & Pfiffner 2001; Korup & Schlunegger 2009 | slope by lithology in the Alps; not reachable, not read | — |

**A lead for the steep end.** These are not Culmann studies:
- Voigtländer, Glade & Turowski (EGU2020-2348 [Sa]) propose that hard 50–90° walls are limited by **tension** from the
  Poisson effect, and name El Capitan and Half Dome.
- Barton & Shen 2018 (*RMRE* 51:3945–3962, doi:10.1007/s00603-018-1558-2 [2]) explain limiting wall heights "of
  approximately 20 m for cliffs in porous tuff to record 1,300 m high mountain walls in granite" by extension strain, as
  tensile strength over Poisson's ratio.
- Their equation was not read. A reading of H ≈ T/(ν·ρg) gives about 1.5 km for 10 MPa granite at ν 0.25 [A]. It would read
  the tensile strength the game already holds, plus a Poisson's ratio per rock.

---

## The best-supported pair per rock

| Rock | c | φ | Source | Method, data | Confidence |
|---|---|---|---|---|---|
| **Granite / diorite, fractured** | **270 kPa** (upper envelope); 28 kPa (lower) | **23°** | Wang, Liu & Sun 2021 | Culmann envelope, 235 rockfall scars, southern Tibet; γ ≈ 26.3 kN/m³ implied | [S] |
| Granite, massive (bound only) | ≥ 2.5–3.4 MPa at φ 30° | — | El Capitan, 900 m | one (H, β) point | [A] |
| Mixed crystalline, SE Tibet | 60–770 kPa | not read | Wang, Clague et al. 2021 | Culmann, 294 large landslides | [2] |
| **Limestone, tectonized** | **50–75 kPa** | **35–45°** (field) | Kallimogiannis et al. 2019 | pseudo-static back-analysis of one 195 m, 47° slope | [S] |
| Limestone, near-surface | 6–7 kPa | 53–55° | Gong et al. 2021; Medwedeff et al. 2025 | Newmark, 68 shallow coseismic landslides | [Sa] / [2] |
| Gneiss / schist, mixed events | 10–35 kPa | 20–45° | Jeandet et al. 2019 | landslide-size inversion, four earthquakes | [Sa] |
| Gneiss / schist, Himalaya | ≥ 5 kPa | < 35° to 49° | Medwedeff et al. 2025 | 2D back-analysis of coseismic landslides | [2] |
| Basalt, **Mars** | 1.6 MPa; 0.7–2.3 MPa | 22°; 8–10° | Imre 2004; Bigot-Cormier & Montgomery 2007 | DEM-fitted distinct elements; Culmann on MOLA | [Sa]; [S] earlier |
| Basalt, Earth | — | — | none | — | — |
| Marble | — | — | none | — | — |
| Quartzite | — | — | none | — | — |
| Rock salt | — | — | none (creep governs) | — | — |

**Reading across the table.**
- Only one new Culmann **relief envelope** was found on Earth outside sedimentary rock: the Wolong granitoid. Its φ (23°) is
  close to Schmidt & Montgomery's sedimentary 17–21°. Its c (28–270 kPa) brackets theirs (60–150 kPa).
- Every regional study that tested lithology found it a **weaker** control than fracturing, weathering, climate or tectonics:
  - Gallen 2015: under a factor of two between units.
  - Medwedeff 2022: weathering over lithology.
  - Clarke & Burbank: equal 32° in granite and schist.
  - Neely 2019: 5× within one granitoid.
- The spread inside granite, from 28–270 kPa on rockfall scars to at least 2.5 MPa under El Capitan, is larger than the gaps
  between the rocks in the table.

## Rocks still without a calibration

1. **Basalt and volcanic rock on Earth.** Nothing found. Only Mars has fits, at 1.6 MPa/22° and 0.7–2.3 MPa/8–10°.
2. **Marble.** Nothing found.
3. **Quartzite.** Nothing found.
4. **Rock salt.** No c or φ. Its relief is set by creep (10¹⁷–10²¹ Pa·s) and dissolution. One relief point: a > 400 m
   escarpment at Jahani.
5. **Gneiss and schist as a relief envelope.** Only coseismic inversions that mix events or lithologies exist, plus modal
   angles of 32–38°.
6. **Limestone as a relief envelope.** Only one slope (50–75 kPa at 35–45°) and one shallow coseismic set (6 kPa at 53°).
   Neither is an envelope over many hillslopes.
7. **Granite, partly.** There is one envelope, fitted on rockfall scars steeper than 45°. Massive walls need about ten times
   its cohesion.
