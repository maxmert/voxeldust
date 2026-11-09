# The rock mass's strength by rock kind, at hillslope scale (ruling B207 item 1)

Read-only literature study, 2026-11-07. The question: a published law, or a chain of them, that gives each ROCK KIND the
steepest slope a rock face of height `H` stands at, so that strong massive rock stands as cliffs and weak rock stands gentle.
The owner's condition (B207): *"Do it if it will not remove believability and will bring cliffs in"*.

It does not repeat `docs/investigation/2026-11-06/cliff_law_sources.md` (Culmann's law, Schmidt & Montgomery's two
sedimentary envelopes, the Hoek–Brown chain, Neely 2019, DiBiase 2023) or `cliff_law_missing_rocks.md` (the per-rock
search: Wolong granitoid, Lefkada limestone, Mars basalt, the empty rows). It builds on them. The glacial half of B207 is
`docs/investigation/2026-11-07/glacial_fine_sources.md`, which needs this note's envelope for its trough walls.

**Marks.**
- **[S]** read at source (full text, or the part cited).
- **[Sa]** the abstract read at source (OpenAlex record or the publisher's or meeting's page).
- **[2]** secondary (a citing paper, a poster, a search snippet).
- **[A]** my own arithmetic on the published equations. The scripts are in the session scratchpad, not the repo.
- **[R]** read in this repository (an earlier note or the code).

---

## 0. The answer in brief

1. **No published law turns a rock kind into its rock mass's strength.** Every bridge from intact rock to the rock mass reads
   a FRACTURE STATE that is a field observation: Selby's spacing and orientation, Hoek–Brown's GSI, Q-slope's RQD/Jn, SSPC's
   spacing and condition. No law gives that state from rock kind, tectonic setting, uplift, age or climate. The mechanisms are
   known qualitatively (§5).
2. **At hillslope scale the rock kind is a weak control.** Fracturing, weathering, glaciation and tectonics are stronger.
   - Granite's own landscape envelopes span 28 kPa to over 2.5 MPa.
   - Granite in a river-cut landscape (central Idaho, 100 kPa / 20°; granitic by its place [A]) is no stronger than Chuckanut
     sandstone (150 kPa / 21°).
3. **Two published mechanisms set the steepest face.**
   - **Shear on a plane through the toe** (Culmann). It governs tall slopes and fractured rock, and it is calibrated on
     landscapes.
   - **Extension (tensile) fracturing behind a steep face** (Barton & Shen 2018). It governs tall walls in massive, sparsely
     jointed rock: `H_t = σ_t/(ρ g ν)`. It reads the rock's tensile strength (which the game holds) and its Poisson's ratio
     (a measured material constant). It reproduces the world's record walls within about 10 % [A].
4. **Recommended (§7).**
   - Keep Culmann, on the body's own `g`.
   - Give each rock FAMILY its own Earth landscape envelope:
     - shale: Santa Cruz, 60 kPa / 20°;
     - sandstone, limestone, slate: Chuckanut, 150 kPa / 21° (today's);
     - granite, quartzite, marble, basalt, andesite, gabbro: Wolong, 270 kPa / 23°.
   - Apply it to bare rock in every province, at the face's own height.
   - Record `H_t` per rock as the ceiling for walls that glaciers carve (B207 item 2). Do NOT use it as a hillslope cap.
5. **What it brings on Earth's gravity.**
   - Crystalline rock: vertical up to 62 m, 62° at 150 m, 41° at 500 m.
   - Sedimentary and slate: 35 m, 48°, 34°.
   - Shale: 17 m, 37°, 28°.
   - Walls hundreds of metres tall come only with the glaciers (item 2), up to each rock's `H_t`:
     - granite 1 455 m;
     - limestone 702 m;
     - sandstone 700 m.

---

## 1. Selby's rock mass strength (RMS) and strength-equilibrium slopes

**Sources.**
- Selby, M. J. (1980). A rock mass strength classification for geomorphic purposes. *Z. Geomorph.* 24(1), 31–51. Not read.
  Its table was read as reproduced in Schmidt 1994 [R: `cliff_law_sources.md` §2].
- Selby, M. J. (1982). Controls on the stability and inclinations of hillslopes formed on hard rock. *ESPL* 7, 449–467,
  doi:10.1002/esp.3290070506 [Sa].
- Selby, M. J. (1982). Rock mass strength and the form of some inselbergs in the central Namib Desert. *ESPL* 7,
  doi:10.1002/esp.3290070509 [Sa].
- Moon, B. P. & Selby, M. J. (1983). Rock mass strength and scarp forms in southern Africa. *Geogr. Ann.* 65A, 135–145,
  doi:10.1080/04353676.1983.11880080 [Sa].
- Moon, B. P. (1984). Refinement of a technique for determining rock mass strength for geomorphological purposes. *ESPL* 9,
  189–193, doi:10.1002/esp.3290090210 [Sa].
- Abrahams, A. D. & Parsons, A. J. (1987). Identification of strength equilibrium rock slopes: further statistical
  considerations. *ESPL* 12, 631–635, doi:10.1002/esp.3290120606 [Sa].
- Augustinus, P. C. (1992). The influence of rock mass strength on glacial valley cross-profile morphometry. *ESPL* 17,
  doi:10.1002/esp.3290170104 [Sa].
- Moore, J. R., Sanders, J. W., Dietrich, W. E. & Glaser, S. D. (2009). Influence of rock mass strength on the erosion rate
  of alpine cliffs. *ESPL* 34, doi:10.1002/esp.1821 [Sa].
- Banks, D. C. (2005). Rock mass ratings (RMRs) predicted from slope angles of natural rock outcrops. *IJRMMS* 42, 440–449,
  doi:10.1016/j.ijrmms.2004.11.005. The title and author were confirmed on OpenAlex. The regression is [2], in
  `cliff_law_sources.md`.

**What the law says.**
- Selby 1982 [Sa] splits hard-rock slopes into two classes.
  - **Joint-controlled slopes:** "joints which dip steeply out of a cliff". These fail as a mass above a critical joint.
    Their stability reads joint friction, roughness and normal stress. "High cliffs which are not undercut have a concave
    profile."
  - **Strength-equilibrium slopes:** slopes "in equilibrium with the mass strength of their rocks". This class includes
    buttressed and unjointed masses, which "develop towards a condition of mass strength equilibrium as cross joints open".
- Moon & Selby 1983 [Sa] found strength equilibrium on the scarps of southern Africa in **basalt, shales, sandstones and
  granites**.
- Selby 1982b [Sa] found it on Namib inselbergs of **schist, gneiss, granite and marble**.

**The envelope.**
- Abrahams & Parsons 1987 [Sa] regress RMS on the slope angle θ over **268 slopes**, "all the data on RMS and θ hitherto
  employed". They define the envelope by the 95 % confidence limits.
- Moon 1984 [Sa] subdivides the intact-strength and spacing scales and refits the envelope on southern African data.
- **The coefficients were not obtained at source.** Neither was the RMS at which a slope stands vertical. The one secondary
  figure (−74° at RMS 25, `cliff_law_sources.md`) shows the linear fit means little outside RMS of about 55–90.

**What it cannot give the game.**
- **No height.** A strength-equilibrium angle is the same for a 20 m and a 500 m face.
- **No c or φ.**
- **Inputs.** Of Selby's seven ratings (`cliff_law_sources.md` §2), the game can compute:
  - intact strength (20 of 100 points): yes, from `T` through UCS;
  - weathering (10): partly, from the climate and the exposure time;
  - joint orientation (20): only in flat-lying provinces;
  - joint spacing (30): only in layered rock, through bed thickness (§5);
  - joint width (7), continuity (7) and groundwater outflow (6): no.

**Evidence against using it for the cap.**
- Moore et al. 2009 [Sa] rated 40 Sierra Nevada alpine cliffs by the Slope Mass Rating. Retreat rate fell exponentially with
  the rating, but they found "no strong independent correlations between rockwall retreat rate and … slope angle".
  Joint orientation was the strongest single parameter.
- Augustinus 1992 [Sa] shows that RMS sets the form of a glacial trough. That is for B207 item 2 (see the glacial note §2.5).

**Verdict.** Selby's classification is the geomorphic statement that "rock slopes adjust to rock mass strength". It is a
rating, not a law, it has no height, and its envelope's coefficients are unverified. Not recommended.

---

## 2. Engineering classifications that give an angle or a Culmann pair

### 2.1 SSPC: Culmann with c and φ from intact strength, spacing and joint condition

**Citation.** Hack, R., Price, D. & Rengers, N. (2003). A new approach to rock slope stability – a probability classification
(SSPC). *Bull. Eng. Geol. Environ.* 62, 167–184, doi:10.1007/s10064-002-0155-4.
- The paper's text was read [S]. Its equations are images and were not extracted.
- The coefficients below are from an application poster that reproduces the paper's worked example: EGU2017-213 [2].
- My arithmetic reproduces that example exactly: 25.1° and 13.5 kPa [A].

**The law.** IRS is the intact rock strength in MPa; its effect "did not further increase" above 132 MPa. SPA is the spacing
factor, up to 1.0. CD is the discontinuity condition, up to 1.0165.

    φ_mass  = 0.2417·IRS + 52.12·SPA + 5.779·CD            (degrees; IRS capped at 132 MPa)
    c_mass  = 94.27·IRS + 28629·SPA + 3593·CD              (Pa)
    H_max   = 1.6·10⁻⁴·c_mass·sin β·cos φ_mass / (1 − cos(β − φ_mass))      when β > φ_mass; unlimited otherwise

- `1.6·10⁻⁴ = 4/γ` with γ = 25 kN/m³, so **H_max is Culmann's law** [A].
- SPA is the product of three set factors read off Taylor's (1980) curves. The curves were not obtained.

**Calibration [S].**
- 184 slopes in the Falset area, Tarragona, NE Spain.
- Rocks from Tertiary conglomerates to Carboniferous slates, including gypsum, shale, granodiorite, limestone and sandstone.
- Most slopes are road cuts 5–25 m high, at most about 45 m.
- Stability was assessed visually by at least 60 observers over 4 years.
- Measured unit weights were 25.5–27.0 kN/m³; one value, 25 kN/m³, was used.
- The paper warns: "a higher value for the intact rock strength maximum may be necessary for significantly higher slopes".

**What it gives at hillslope scale [A]** (γ 25 kN/m³):

| Rock mass | IRS | SPA | CD | φ | c | Vertical to | 15 m | 45 m | 150 m | 500 m |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| massive, strong | 132 | 1.0 | 1.0165 | 89.9° | 44.7 kPa | 8 km | 90° | 90° | 90° | 90° |
| strong, wide joints | 100 | 0.8 | 0.9 | 71.1° | 35.6 kPa | 34 m | 90° | 87.5° | 80.0° | 75.9° |
| moderate | 50 | 0.5 | 0.7 | 42.2° | 21.5 kPa | 7.8 m | 75.6° | 60.3° | 51.6° | 47.2° |
| the poster's slope | 13 | 0.363 | 0.523 | 25.1° | 13.5 kPa | 3.4 m | 51.1° | 38.4° | 31.8° | 28.6° |
| weak, fractured | 5 | 0.2 | 0.5 | 14.5° | 8.0 kPa | 1.7 m | 31.4° | 22.9° | 18.7° | 16.7° |

- SSPC puts the strength in φ: c never passes about 45 kPa.
- Fitted on faces up to 45 m, it holds strong rock at 70–90° at any height. That is outside its data. At 500 m it would stand
  most strong rock steeper than every landscape envelope (§4).
- SPA and CD are field observations, like GSI.

**Verdict.** SSPC is the only published law with the form the game needs: Culmann, with c and φ from intact strength plus a
fracture state. But it is calibrated on road cuts under 45 m, and it still needs the fracture state. Not recommended for
hillslopes. It is useful as a reading for faces under 45 m.

### 2.2 Q-slope: an angle from the Q-system

**Citations.**
- Bar, N. & Barton, N. (2017). The Q-slope method for rock slope engineering. *RMRE* 50,
  doi:10.1007/s00603-017-1305-0. Not read.
- The law as restated in Barton, Shen & Bar (2024), *J. Eng. Res.* 4(9), doi:10.22533/at.ed.317492414035 [S].

**The law [S].** `β = 20·log₁₀ Q_slope + 65°`. Q_slope is 10 at 85°, 1 at 65°, 0.1 at 45° and 0.01 at 25°.
- `Q_slope = (RQD/Jn)·(Jr/Ja)_O·(J_wice/SRF_slope)`: block size, joint shear strength, and the environment and stress.
- It was first stated for slopes under 30 m and "has now been extended to much larger slope heights".
- It rests on more than 400 case records, mostly mine and civil slopes.

**Verdict.** The angle has no height dependence, and every input is a field observation. Not recommended.

### 2.3 Hoek–Brown with GSI at hillslope scale: why it overpredicts

The Hoek–Brown 2002 chain is in `cliff_law_sources.md` §3. Below it is run on its own slope relation (σ′3max from the slope
height) and fed into Culmann, solving for the height at which the face stands vertical. The implementation reproduces Hoek
2002's worked example: 0.348 MPa, 27.61° [A].

| Rock (σci, m_i) | D | GSI 30 | GSI 50 | GSI 70 | GSI 95 |
|---|---:|---:|---:|---:|---:|
| granite (263 MPa, 32) | 0 | 4.4 km | 9.9 km | 20 km | 50 km |
| granite | 1 | 326 m | 1.7 km | 7.3 km | 42 km |
| sandstone (73 MPa, 17) | 1 | 48 m | 267 m | 1.2 km | 7.1 km |
| shale (25 MPa, 6) | 1 | 7 m | 41 m | 198 m | 1.4 km |

The table gives the height a vertical face stands to [A], with γ 26 kN/m³.

- Even "very disturbed" (D = 1), poor (GSI 30) granite stands vertical 326 m. The Wolong envelope of fractured granitoid
  stands it 62 m.
- On weak rock (σci 2–25 MPa, m_i 6), no GSI from 15 to 55 at D 0–1 brings c to Santa Cruz's 60 kPa at φ 20°. The cohesion
  runs about 4–6 times too high at the matching friction [A]. This agrees with the earlier note.
- Barton, Shen & Bar 2024 [S] say the same of every shear (Mohr–Coulomb) solution for intact brittle rock. For a vertical
  cut, `2c/γ·tan(45° + φ/2) ≤ H_c ≤ 4c/γ·tan(45° + φ/2)`, with c from `c = ½√(σc·σt)` (Barton 1976). Such solutions overpredict
  the observed wall heights "3 to 6 times". For example, sandstone gives 3 001 m and granite 5 456 m against a few hundred
  metres to 1.3 km observed.

**Verdict.** Hoek–Brown's shear strength at hillslope scale is far too high for cliffs. It also carries GSI and D as knobs.
Not recommended.

---

## 3. The tall-wall limit: extension strain (Barton & Shen)

**Citations.**
- Barton, N. & Shen, B. (2018). Extension strain and rock strength limits for deep tunnels, cliffs, mountain walls and the
  highest mountains. *RMRE* 51, 3945–3962, doi:10.1007/s00603-018-1558-2. Paywalled, not read.
- Barton, N., Shen, B. & Bar, N. (2024). Limited heights of vertical cliffs and mountain walls linked to fracturing in deep
  tunnels – Q-slope application if jointed slopes. *J. Eng. Res.* 4(9), doi:10.22533/at.ed.317492414035, CC BY-NC-ND [S].
  It restates the 2018 law.
- Voigtländer, A., Glade, R. C. & Turowski, J. M. (2019, 2020). 3 failure limits to relief. AGU FM 2019 EP51F; EGU2020-2348,
  doi:10.5194/egusphere-egu2020-2348 [Sa]. Abstracts only, no equations published.

**The law [S].**
- Extension strain is `ε₃ = (σ₃ − ν·σ₁)/E′`. Tensile fracturing starts when it reaches `σ_t/E′`.
- So `σ₁(spalling) = (σ_t + σ₃)/ν`.
- Behind a free face σ₃ = 0. Taking σ₁ ≈ γH at the foot of a vertical wall gives

      H_critical = σ_t / (γ·ν)          (Barton's eq. 4, written there as 100·σ_t/(γν) with σ_t in MPa and γ in t/m³)

- The 2024 paper assumes the rock is "intact or sparsely jointed". The authors doubt the assumption holds for jointed rock
  "except in the case of cliff failures in (horizontally) bedded rock, since the tensile failure planes would be at
  right-angles to such beds". For jointed slopes they turn to Q-slope.
- Voigtländer et al. [Sa] state the same criterion for "steep (50–90°), hard and rocky landscapes". Theirs includes the slope
  angle, but the equation was not found. They read: "failure shifts from sliding to toppling and falling with height"; the
  criterion "predicts yielding at the slope base, producing surface-parallel fractures". El Capitan and Half Dome are named.

**The calibration [S].** The world's walls by rock (Barton et al. 2024 Fig. 3):

| Wall | Rock | Height |
|---|---|---:|
| Great Trango Tower, Karakoram | granite | ~1 340–1 350 m (the probable record) |
| Mirror Wall, Baffin Island | granite | ~1 200 m |
| El Capitan, Yosemite | granite | 950–1 000 m |
| West Temple, Zion | sandstone | 650–700 m |
| Beachy Head, England | bedded chalk | 75–100 m |
| Cappadocia, Turkey | porous tuff | 15–20 m |

- Their worked values use σ_t 10 MPa and γ 27.5 kN/m³ for granite, and 5 MPa and 25 kN/m³ for sandstone, both with ν 0.25.
  These give 1 456 m and 800 m, "perhaps 20–30 % too high". The authors blame weathering of the face's tensile strength.
- Exposed tensile strengths range from "5–10 MPa for exposed granite down to 0.05–0.1 MPa for exposed tuff".

**The game's chain [A].**
- The game's `T` is the Brazilian (indirect) strength. The law needs the direct strength.
- Perras & Diederichs 2014 [2, `cliff_law_sources.md` §3] give the direct strength as `f·T_Braz`, with f = 0.7 for
  sedimentary, 0.8 for igneous and 0.9 for metamorphic rock.
- With AASHTO's mean Poisson's ratios (§6), the conversion brings the law onto the records:
  - granite: 1 455 m against Trango's 1 340 m (+8 %);
  - sandstone: 700 m against West Temple's 650–700 m.
- **Caution:** Barton attributes the 20–30 % to weathering, not to the test type. The agreement may be a coincidence.

**Height scales with 1/g** [A, from the law]. On a body of gravity g_b the wall is `H_t·g_E/g_b`.

**What it is for.**
- It is the CEILING for a vertical wall in massive rock of a given kind.
- It is not the angle a hillslope stands at. In massive granite at hillslope scale, Neely's NSJM catchments reach 57°, not
  90° [R].
- The kilometre walls on Earth are carved by glaciers in strong jointed rock (Matthes 1930, via the glacial note [R]) or
  stand as monoliths.
- In massive rock Martel 2006 [Sa] states the companion law for sheeting joints. Opening fractures parallel to a convex
  surface form where `P·k > ρg·cos β`, with P the compressive stress parallel to the surface and k the surface curvature.
  They are "best developed beneath convex surfaces in massive rocks" and develop "to depths of at least 100 m". Martel 2017
  (*JSG*, doi:10.1016/j.jsg.2016.11.003) reviews two centuries of the subject. Not read.

---

## 4. Landscape-scale strength by rock: what Earth's slopes say

The earlier notes give the full tables. Here they are gathered by rock family, with the items added today.

| Rock and setting | c | φ | Method | Source |
|---|---|---|---|---|
| Fractured shale, Santa Cruz (landslide planes) | 69 ± 32 kPa | 20 ± 6° | laboratory, Keefer 1991 | [R] |
| Santa Cruz marine sedimentary rock (shale, siltstone, sandstone) | 60 kPa | 20° | Culmann upper envelope, 82 slides | [R] |
| Chuckanut Fm., folded Eocene sandstone and mudstone | 150 kPa | 21° | Culmann upper envelope, 204 transects | [R] |
| Young clastic rocks, Topatopa Mtns. | 3–60 kPa | 24–44° | Culmann, ridge-to-channel | Townsend et al. 2020 [Sa] |
| Tectonized limestone, Lefkada (one slope) | 50–75 kPa | 35–45° | pseudo-static back-analysis | [R] |
| **Central Idaho (the Idaho batholith; granitic by place [A]), fluvial valleys** | **100 kPa** | **20°** | Culmann upper envelope | Amerson, Montgomery & Meyer 2007, via the glacial note [R] |
| **Central Idaho, glaciated valleys** | **300 kPa** | **25°** | Culmann upper envelope | same [R] |
| Granite and diorite, Wolong, southern Tibet | 270 kPa (upper); 28 kPa (lower) | 23° | Culmann envelopes, 235 rockfall scars | Wang, Liu & Sun 2021 [R] |
| 15 map units, Longmen Shan | 70–107 kPa | 30° (prescribed) | Newmark, coseismic slides | Gallen, Clark & Godt 2015 [Sa] |
| Crystalline rock, SE Tibet | 60–770 kPa | — | Culmann, 294 large slides | [R] |
| Granitoid: fractured SGM against massive NSJM | about 3× the cohesion | — | Culmann on single cliffs | DiBiase et al. 2018, via Neely [R] |
| Massive granite, El Capitan (a bound) | ≥ 2.5–3.4 MPa | at φ 30° | one wall | [R] |
| Basalt walls, Mars | 0.7–2.3 MPa; 1.6 MPa | 8–10°; 22° | Culmann; DEM-fitted distinct elements | [R] |

**What the table says.**
- **Within one rock the spread is larger than between rocks.**
  - Granite runs from 28 kPa (Wolong's lower envelope) through 100 kPa (Idaho, fluvial) and 270–300 kPa (Wolong upper,
    Idaho glaciated) to ≥ 2.5 MPa (El Capitan).
  - Sedimentary rock runs 3–150 kPa.
- **Granite in a fluvial landscape is not stronger than folded sandstone.** Idaho's 100 kPa / 20° is below Chuckanut's
  150 kPa / 21°.
- **Glaciation and massiveness make granite stronger.** Idaho glaciated reads 3× its fluvial envelope. El Capitan reads 10×
  or more.
- **Every regional study that tested lithology found it weaker than other controls:**
  - Gallen 2015 [Sa]: "climatic and tectonic factors overwhelm lithologic differences"; the units differ "by less than a
    factor of two".
  - Townsend 2021 [Sa]: "lithology alone is unlikely to adequately capture the role of rock strength". Strength follows
    maximum burial depth (200 kPa to about 5 MPa) and, within one unit, erosion rate (300 kPa–1.5 MPa).
  - Medwedeff et al. 2021/2022 (*JGR-ES*, doi:10.1029/2021JF006240) [Sa]: strength depends "more on the degree of chemical
    and physical weathering, rather than the mineral and textural differences between the metamorphic lithologies".
    Ridge tops weather to soil-like velocities.
  - Clarke & Burbank 2010 [R]: equal modal slopes of ~32° in Fiordland granite and gneiss and in Southern Alps schist.
- **Threshold landscapes stand at 30–40° in fractured orogens** (Montgomery 2001; Korup 2008; Burbank 1996) [R].

---

## 5. The fracture state: what controls it, and whether a law gives it

| Control | What is published | Form | Source |
|---|---|---|---|
| Tectonic strain | "Tectonic deformation riddles the upper crust with fractures … fragmented into blocks down to the scale of boulders"; "deeply exhumed lower crust and posttectonic igneous rock, never deformed under brittle conditions and not deformed recently, should be less susceptible" | qualitative; no strain-to-spacing law | Molnar, Anderson & Anderson 2007, *JGR* 112, F03014, doi:10.1029/2005JF000433 [Sa] |
| Active faulting | Eastern San Gabriel Mtns. (active Cucamonga thrust, 5× the erosion rate): granitic and metamorphic rock "fractured at decimeter or finer spacing". Northern San Jacinto Mtns. (no active faulting): "massive, with meter-scale or larger fracture spacing", escarpments 2–3 km high | two sites; about 5× the fracture density | DiBiase & Rossi 2015, AGU EP41C-0934 [Sa]; DiBiase, Rossi & Neely 2018, *Geology* 46, 399–402, doi:10.1130/G40006.1 [Sa] |
| Intact strength against tectonics | "For a given intact rock strength, a threshold fracture-density exists". Weak Southern Alps rock is "pervasively fractured … to the verge of instability". Strong Fiordland rock stays under the threshold, so landslides need geomorphic fracturing near the surface (fractured zone about 15 m against 50 m) | qualitative threshold | Clarke & Burbank 2011, *JGR* 116, F04009, doi:10.1029/2011JF001987 [Sa]; 2010 [R] |
| Topographic stress | The fracture-rich zone's base mirrors the topography where horizontal tectonic stress over gravitational stress is large, and parallels it where small | a law for the DEPTH of fracturing, not the density | St. Clair et al. 2015, *Science* 350, doi:10.1126/science.aab2210 [Sa] |
| Convex massive rock | sheeting joints where `P·k > ρg·cos β` | a law for WHERE surface-parallel joints open | Martel 2006, *GRL* 33, doi:10.1029/2005GL024710 [Sa] |
| Layered rock | joint spacing ≈ the mechanical layer's thickness (ratio 0.8–1.2); thick layers saturate at `s = a·t/(b + t)` with `a = 2πC²/(νρgE)` (Souffaché & Angelier); FlatShelf's mechanical layers average about 0.77 m [A] | a law, for sedimentary layers | Bai & Pollard 2000; Ji 2023; Narr & Suppe 1991 [R: `bed_thickness_sources.md` §3] |
| Weathering and time | strength rises with burial depth and erosion rate (less time in the weathering zone); ridge tops weather most | trends | Townsend 2021; Medwedeff 2022 [Sa] |
| Review | fractures "regulate cohesion"; research "hampered by a lack of research coordination across scales" | review | Scott & Wohl 2019, *ESPL* 44, doi:10.1002/esp.4473 [Sa] |

**Verdict.**
- **No published law gives the fracture density of a rock mass at hillslope scale** from what the game holds.
- The one quantitative piece is in layered rock: joint spacing from bed thickness. Even there, nothing published maps spacing
  to a landscape-scale cohesion.
- The other controls are named mechanisms with two-site or few-site Earth numbers: tectonic damage, intact strength against
  the fracture threshold, and weathering.
- So the fracture state can enter the game only as a NAMED EARTH CALIBRATION: a landscape envelope chosen per rock family.
  Optionally it can be a named scatter around it (§7.6).

---

## 6. Material constants for the game's rocks

| Rock | T (Brazilian, MPa) [R: `strata.rs`] | f (direct/Brazilian) [2] | σ_t direct (MPa) [A] | ν (AASHTO mean, n) [S] | γ (kN/m³) | φ_b basic friction (°) [S] |
|---|---:|---:|---:|---|---:|---|
| shale | 3 | 0.7 | 2.1 | 0.09 (3) — too few | 24.5 [A-i] | mudstone 27–33 |
| salt | 2 | 0.7 | 1.4 | — | 21.3 [A-i] | — |
| sandstone | 5 | 0.7 | 3.5 | 0.20 (12) | 25.0 [S Barton] | 25–35 |
| limestone | 6 | 0.7 | 4.2 | 0.23 (19) | 26.0 [A-i] | 27–37 |
| marble | 7 | 0.9 | 6.3 | 0.28 (5) | 26.5 [A-i] | — |
| slate | 8 | 0.9 | 7.2 | — | 27.0 [A-i] | 27 (wet) |
| granite | 10 | 0.8 | 8.0 | 0.20 (22) | 27.5 [S Barton] | 29–35 |
| andesite | 10 | 0.8 | 8.0 | — (basalt's 0.23 borrowed) | 25.5 [A-i] | porphyry 31 |
| basalt | 12 | 0.8 | 9.6 | 0.23 (11) | 28.4 [A-i] | 31–38 |
| gabbro | 12 | 0.8 | 9.6 | 0.18 (3) | 29.4 [A-i] | dolerite 32–36 |
| quartzite | 15 | 0.9 | 13.5 | 0.14 (6) | 26.0 [A-i] | — |

- **ν.** AASHTO's table of intact Poisson's ratios, as reproduced in Lógó & Vásárhelyi 2019, *Period. Polytech. Civ. Eng.*
  63(4), 1030–1037, doi:10.3311/PPci.14946, Table 1 [S]. Gercek 2007 (*IJRMMS* 44, 1–13) was not read.
- **φ_b.** Basic friction angles compiled by Barton (1973, 1976) and Coulson (1972), as reproduced in Alejano, González &
  Muralha 2012, *RMRE* 45, 1023–1035, doi:10.1007/s00603-012-0265-7, Table 1 [S].
- **γ [A-i].** Typical handbook values. The game holds no rock density, only the body's bulk density. A source is owed if γ is
  used per rock. The Culmann classes in §7 keep each envelope's own fitted γ instead, so they do not need these.

---

## 7. Recommended law for the game

### 7.1 The law

    H_c(β) = 4c·sin β·cos φ / ( ρ g [1 − cos(β − φ)] )           (Culmann; Schmidt & Montgomery 1995)

- A bare-rock face of height `H` stands at most at the β whose `H_c(β) = H`. Under `H_c(90°) = (4c/ρg)·tan(45° + φ/2)` it
  stands vertical.
- (c, φ, ρ) are the rock FAMILY's Earth landscape envelope, from the table below. ρ is the envelope's γ over the 9.81 m/s²
  it was weighed in, as today's code does. g is the body's own.
- This is exactly today's `CliffLaw`. Only the pair it reads changes, from one pair to one per family.

| Family | Game rocks | c | φ | γ | Calibration body |
|---|---|---:|---:|---:|---|
| **W**, fissile and weak | shale; salt (a stand-in, see the risks) | 60 kPa | 20° | 20 kN/m³ | Santa Cruz Mtns. upper envelope (Schmidt & Montgomery 1995), matched by Keefer's fractured shale (20 ± 6°, 69 ± 32 kPa) |
| **F**, sedimentary and foliated | sandstone, limestone, slate | 150 kPa | 21° | 25 kN/m³ | Chuckanut Fm. (Schmidt & Montgomery 1995), today's pair; checks: Darrington phyllite, Lefkada limestone |
| **B**, crystalline | granite, quartzite, marble, basalt, andesite, gabbro | 270 kPa | 23° | 26.25 kN/m³ | Wolong granite and diorite (Wang, Liu & Sun 2021), the authors' "maximum strength" of the rock mass; checks: Idaho glaciated 300 kPa / 25°, NSJM/SGM 3× |

- **The ceiling for carved walls (item 2).** No vertical wall stands taller than `H_t = f·T/(ρ g ν)` (Barton & Shen 2018),
  using §6's constants.
- It is used where B207 item 2's glacial walls (or a later undercut law) hold a face steeper than the family's envelope. It
  is not used as a hillslope cap.

### 7.2 Inputs and where they come from in the game

| Input | Where | Status |
|---|---|---|
| rock at the point | its bed (`BedLaw::layer`, `Province::rocks()`) | held |
| family W/F/B | a table by rock, ONE row per `Stratum` | new data: a named Earth calibration |
| c, φ, γ per family | the three envelopes above | sourced |
| g | `body.facts.gravity_mm_s2` | held |
| H, the face's height from toe to crest | flat beds: the bed's thickness, as today; bare rock elsewhere: the hillslope's relief (Schmidt & Montgomery's ridge-to-valley relief; Townsend's ridge-to-channel height) | the 16 m solve must define it; not held per point today |
| where the rock is bare | DiBiase 2023's ramp: soil to 35°, bare rock ramping to `S_c,rock = β_c(H_hillslope)` | `cliff_law_sources.md` §4 |
| T, f, ν (ceiling only) | `tensile_strength_mpa`, Perras & Diederichs, AASHTO | held; f and ν are new constants |

- The family follows the ROCK, not the province.
- A province edge (an 8 km node edge) therefore never changes the law by itself. Only a bed contact does, which is a real
  geological edge.

### 7.3 Worked numbers per rock, on Earth's gravity [A]

The home planet's g of 9.818 m/s² changes them by 0.1 %.

| Rock | Family | Vertical up to | 50 m | 150 m | 500 m | 1 000 m | Ceiling `H_t` (massive, carved) |
|---|---|---:|---:|---:|---:|---:|---:|
| shale | W | 17 m | 55.5° | 37.4° | 28.4° | 25.7° | — (fissile; the formula's 952 m is meaningless) |
| salt | W (stand-in) | 17 m | 55.5° | 37.4° | 28.4° | 25.7° | — (creep governs) |
| sandstone | F | 35 m | 76.7° | 48.3° | 33.8° | 29.5° | 700 m (Zion 650–700 m) |
| limestone | F | 35 m | 76.7° | 48.3° | 33.8° | 29.5° | 702 m |
| slate | F | 35 m | 76.7° | 48.3° | 33.8° | 29.5° | — (foliated; tension across cleavage not held) |
| marble | B | 62 m | 90° | 62.0° | 41.2° | 35.0° | 849 m |
| granite | B | 62 m | 90° | 62.0° | 41.2° | 35.0° | 1 455 m (Trango 1 340 m, El Capitan ~1 000 m) |
| andesite | B | 62 m | 90° | 62.0° | 41.2° | 35.0° | 1 364 m (ν borrowed) |
| basalt | B | 62 m | 90° | 62.0° | 41.2° | 35.0° | 1 470 m |
| gabbro | B | 62 m | 90° | 62.0° | 41.2° | 35.0° | 1 814 m |
| quartzite | B | 62 m | 90° | 62.0° | 41.2° | 35.0° | 3 709 m (see risk 5) |

**Heights at a given angle [A].**

| Family | 35° up to | 45° up to | 60° up to |
|---|---:|---:|---:|
| W | 190 m | 85 m | 42 m |
| F | 433 m | 183 m | 87 m |
| B | 994 m | 368 m | 163 m |

**Against today.**
- Today the 16 m solve holds every point at tan 35°, and flat-lying hard beds at Perne under F (B206).
- With the law:
  - crystalline rock in every province stands steeper: crags vertical to 62 m, 60° to 163 m;
  - shale stands gentler than the soil's threshold wherever its slopes pass 190 m. This is Schmidt & Montgomery's "limit to
    relief", the law's own way of making weak rock gentle;
  - the flat-lying sandstone and limestone beds are unchanged, still F.

### 7.4 On other bodies

- Every height scales by `g_E/g_b` for the same rock [A, from both laws].

| Gravity | B vertical | B at 500 m | F vertical | W vertical | Granite `H_t` | Sandstone `H_t` |
|---|---:|---:|---:|---:|---:|---:|
| 9.818 (home) | 62 m | 41.2° | 35 m | 17 m | 1 455 m | 700 m |
| 3.72 (Mars-like) | 164 m | 56.6° | 92 m | 45 m | 3 836 m | 1 846 m |
| 1.62 (Moon-like) | 376 m | 79.7° | 211 m | 104 m | 8 808 m | 4 239 m |

- **Not modelled: the stress level.** Hoek–Brown's curved envelope says c′ falls and φ′ rises at low g (granite GSI 50:
  4.0 MPa / 58° on Earth against 2.4 MPa / 64° on Mars) [R]. The pure 1/g scaling may slightly overstate low-g walls.
- **The opposite pull: dry bodies.** Mars's back-calculated basalt walls are 1–2 orders stronger than Earth's envelopes
  (0.7–2.3 MPa). Their authors blame fewer discontinuities, not g. A dry body's rock mass may be stronger than Earth's wet,
  weathered one, and no law carries that (Medwedeff: weathering dominates).

### 7.5 What is uncalibrated

- **The family table itself.** Only shale (Keefer's tests under Santa Cruz), interbedded sandstone (Chuckanut) and granite
  (Wolong; Idaho) have their own landscape envelopes. The rest are borrowed:
  - limestone and slate from Chuckanut;
  - marble, quartzite, basalt, andesite and gabbro from Wolong;
  - salt from Santa Cruz.
- **The fracture state.** No law gives it (§5). The family envelope stands in for an average one.
- **H for bare rock outside flat beds.** The law needs the face's own height. Which point-wise measure the 16 m solve uses
  is a design choice, not a law.
- **The ceiling's** f, the AASHTO ν for andesite, slate and salt, and every γ but granite's and sandstone's.
- **The lean of walls taller than `H_t`.** No published angle law exists for massive rock past its vertical limit.
  Voigtländer's angle-dependent criterion is unpublished.

### 7.6 Risks to believability

1. **Too many crags in crystalline rock.**
   - The 16 m solve holds most hillslope points at the cap today, at tan 35°. Raising the cap in B rock lets them steepen
     to the cap: 62° at 150 m, 69° at 115 m.
   - Neely's NSJM, massive granite, reaches only 57° as a catchment-mean threshold at about 115 m of relief. Bare rock on a
     15 m grid averages 45–48° in both ranges [R].
   - So B used as a hard cap on every bare point can over-steepen granite mountains by about 10°.
   - Cure: let B's angle be DiBiase 2023's `S_c,rock`, the top of the bare-rock ramp, not a cap every point reaches.
2. **Walls in the wrong rock.**
   - Never give the ceiling `H_t` to fissile or foliated rock. With AASHTO's ν of 0.09, shale would "stand" 952 m.
   - Never give `H_t` as a hillslope cap anywhere. Every strong rock would stand 0.7–1.8 km vertical, the "El Capitan
     everywhere" landscape; NSJM's 2–3 km escarpments are not vertical.
3. **Uniform rock.**
   - One envelope per family makes every granite alike. Earth has 5× the fracture density within one granitoid, and 3× the
     cohesion (DiBiase 2018).
   - A NAMED scatter of c within that published factor, drawn per region around the family's value, would break the
     sameness. Its spatial scale has no law; it should follow the beds or the 128 m tiles, never the 8 km node grid.
4. **Seams.**
   - The family follows the rock, so a change only appears at a bed contact, which is lawful.
   - Keying the family to the PROVINCE instead (for example tectonic fracturing in fold belts, per Molnar) would draw cliffs
     that stop at 8 km node edges: a grid seam. Do not do it without a law that varies continuously.
5. **Quartzite's ceiling.**
   - ν 0.14 gives `H_t` 3.7 km. No quartzite wall near that exists; Roraima and Table Mountain walls are hundreds of metres.
   - Quartzite masses are densely jointed (brittle), so the sparse-jointing premise of Barton's law fails. The ceiling for
     quartzite should not be used until a jointed form exists.
6. **Salt.**
   - A frictional limit is the wrong law over geological time: salt flows (10¹⁷–10²¹ Pa·s) and dissolves [R].
   - W is a stand-in only.
7. **Below the grid.**
   - W and F faces are vertical only under 17–35 m, one or two 16 m cells. Only B's 62 m faces (about 4 cells) and carved
     walls read as cliffs at 16 m.
8. **Expect a modest change.**
   - Earth's evidence (§4) says item 1 alone gives steeper crystalline mountains with crags, not big walls.
   - The cliffs of hundreds of metres on Earth's mountains are glacial (Idaho glaciated 3× its fluvial envelope; Yosemite,
     Norway, Baffin) or massive monoliths.
   - The owner should judge item 1 and item 2 together.

### 7.7 The bench (before any build)

Pairs on B207's eight stands:
- (a) today;
- (b) the three families as a hold on bare rock, with H = the hillslope relief;
- (c) the same, with B as the ramp's top rather than a cap.

Measured for each:
- cells past 45°, 55°, 65° and 80°, by rock family;
- the 15 m-scale mean bare-rock slope, against Neely's 45–48°;
- side views of the folded-belt and basement peaks.

The glacial note's trough walls read the same families.

---

## 8. Not reached or not read

- Selby 1980 and 1993 (the envelope's coefficients; which RMS stands vertical).
- Moon 1984's envelope.
- Augustinus 1995 (*Geomorphology* 14, 87–97).
- Orr 1992 (RMR to stable angle; AusIMM, paywalled).
- Fernández et al. 2008 (*BEGE* 67, 153–164; slope against RMR in the Betics).
- Kley & Lutton 1967; Hoek & Bray's chart of height against angle.
- Terzaghi 1962.
- Gerber & Scheidegger.
- Jaboyedoff.
- Wyllie & Mah.
- Marinos & Hoek 2000's typical GSI ranges per rock.
- Gercek 2007's ν table.
- Townsend 2020 and 2021 full texts: Wiley and Deep Blue refused automated access.
- Barton & Shen 2018's own table 2 (an image in the 2024 restatement).
- DiBiase 2018's full text (the 3× cohesion is via Neely).
- Goehring et al. on columnar joint spacing in basalt.

---

## Sources (new in this note)

- Alejano, L. R., González, J. & Muralha, J. (2012). *RMRE* 45, 1023–1035. doi:10.1007/s00603-012-0265-7 [S]
- Bar, N. & Barton, N. (2017). *RMRE* 50. doi:10.1007/s00603-017-1305-0 [via Barton et al. 2024]
- Barton, N. & Shen, B. (2018). *RMRE* 51, 3945–3962. doi:10.1007/s00603-018-1558-2 [via Barton et al. 2024]
- Barton, N., Shen, B. & Bar, N. (2024). *J. Eng. Res.* 4(9). doi:10.22533/at.ed.317492414035 [S]
- Clarke, B. A. & Burbank, D. W. (2011). *JGR* 116, F04009. doi:10.1029/2011JF001987 [Sa]
- DiBiase, R. A. & Rossi, M. W. (2015). AGU Fall Meeting, EP41C-0934 [Sa]
- DiBiase, R. A., Rossi, M. W. & Neely, A. B. (2018). *Geology* 46, 399–402. doi:10.1130/G40006.1 [Sa]
- Gallen, S. F., Clark, M. K. & Godt, J. W. (2015). *Geology* 43, 11–14. doi:10.1130/G36080.1 [Sa]
- Hack, R., Price, D. & Rengers, N. (2003). *BEGE* 62, 167–184. doi:10.1007/s10064-002-0155-4 [S; equations via the EGU2017-213
  poster]
- Lógó, B. A. & Vásárhelyi, B. (2019). *Period. Polytech. Civ. Eng.* 63(4), 1030–1037. doi:10.3311/PPci.14946 [S]
- Martel, S. J. (2006). *GRL* 33. doi:10.1029/2005GL024710 [Sa]
- Medwedeff, W. G. et al. (2021). *JGR-ES*. doi:10.1029/2021JF006240 [Sa]
- Molnar, P., Anderson, R. S. & Anderson, S. P. (2007). *JGR* 112, F03014. doi:10.1029/2005JF000433 [Sa]
- Moon & Selby 1983; Moon 1984; Selby 1982a, b; Abrahams & Parsons 1987; Augustinus 1992; Moore et al. 2009 [Sa], as cited
  in §1
- Scott, D. N. & Wohl, E. (2019). *ESPL* 44. doi:10.1002/esp.4473 [Sa]
- St. Clair, J. et al. (2015). *Science* 350. doi:10.1126/science.aab2210 [Sa]
- Townsend, K. F., Gallen, S. F. & Clark, M. K. (2020). *JGR-ES* 125, e2020JF005665 [Sa]
- Townsend, K. F., Clark, M. K. & Zekkos, D. (2021). *JGR-ES* 126, e2020JF005694 [Sa]
- Voigtländer, A., Glade, R. C. & Turowski, J. M. (2020). EGU2020-2348. doi:10.5194/egusphere-egu2020-2348 [Sa]
