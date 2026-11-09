# The cliff law's sources (ruling B191)

Read-only literature study, 2026-11-06. It answers six questions about THE CLIFF LAW: what the law is, which rock-mass
cohesion `c` and friction angle `φ` it reads, and whether any published law derives those from what the game holds. The
game holds lithology, the intact (Brazilian) tensile strength `T` per rock (`vd_terrain::strata::tensile_strength_mpa`:
shale 3, salt 2, sandstone 5, limestone 6, marble 7, slate 8, granite 10, andesite 10, basalt 12, gabbro 12, quartzite 15
MPa), hard and soft beds, and the body's `g`.

**Marks.**
- **[S]** read at source (the paper, its long form, or the author's own manuscript).
- **[2]** secondary (an abstract, or another paper's restatement).
- **[A]** my own arithmetic on the published equations. The scripts live in the session scratchpad, not the repo.

---

## 1. Schmidt & Montgomery 1995: the Culmann limit to relief

**Citation.** Schmidt, K. M. & Montgomery, D. R. (1995). Limits to relief. *Science* 270(5236), 617–620.
doi:10.1126/science.270.5236.617.

- The Science paper is paywalled and was **not read**.
- Its long form was read [S]: Schmidt, K. M. (1994). *Mountain scale strength properties, deep-seated landsliding, and
  relief limits.* MSc thesis, University of Washington. Washington DNR report TFW-SH10-95-001.
- The equation was confirmed in three more sources [S]:
  - Montgomery 2001, *AJS* 301:432, Eq. 7, doi:10.2475/ajs.301.4-5.432.
  - Bigot-Cormier & Montgomery 2007, *EPSL* 260:179, Eq. 1, doi:10.1016/j.epsl.2007.05.028.
  - The thesis, Appendix B, Eq. B-8.

**The equation [S].**

    H_c(β) = 4c·sin β·cos φ / ( ρg·[1 − cos(β − φ)] )        (ρg = γ, the unit weight)

The failure plane that needs the most cohesion dips at α = (β + φ)/2 (thesis Eq. B-7).

Two limits [A, from the equation]:
- **Infinite height.** H_c → ∞ as β → φ. A slope of any height stands at φ.
- **Vertical face.** H_c(90°) = (4c/ρg)·tan(45° + φ/2).

**Assumptions [S, thesis Appendix B and Ch. 2].**
- Two-dimensional, a unit-width slice, limit equilibrium at F = 1.
- One plane of failure through the toe, cutting a rigid wedge.
- A uniform Mohr–Coulomb material, τ = c + σ tan φ.
- A planar slope face under a level crest, with the headscarp in the upper surface.
- Dry: no pore pressure and no tension crack.
- No seismic load, and no resistance at the sides of the slice.

Against Taylor's circular failure, the Culmann form gives a stability number 16 % lower for slopes of 45–90°. The gap
grows to 56 % for slopes of 15–45°. So cohesion back-calculated with Culmann is an **upper bound** [S].

The fits in the thesis used Hoek & Bray's plane-failure extension of Culmann [S]. That form adds a tension crack, places
the headscarp in the face, and allows dry or saturated ground. The values below are the dry fits.

**What was fitted [S].** Each fit is the upper envelope ("limit to topographic development") of hillslope relief against
gradient. It is drawn over stable slopes and deep-seated landslides together.
- Northwest Cascades: 204 ridge-to-valley transects of the Chuckanut Formation, 34 of them rockslides.
- Santa Cruz Mountains: 82 landslides from the 1989 Loma Prieta earthquake.

| Material and place | φ (°) | c (kPa) | γ (kN/m³) | Source |
|---|---:|---:|---:|---|
| Chuckanut Fm., Eocene sandstone/conglomerate with siltstone/mudstone; anti-dip slopes (the whole formation's limit) | 21 | 150 | 25 | the envelope fit |
| Chuckanut Fm., dip slopes | 17 | 120 | 25 | the envelope fit |
| Santa Cruz Mtns., marine sedimentary rocks (shale, siltstone, sandstone) | 20 | 60 | 20 | the envelope fit |
| Santa Cruz fractured shale from landslide failure planes (Keefer 1991) | 20 ± 6 | 69 ± 32 | 20–23 | laboratory tests |
| Chuckanut siltstone/shale, weak beds | 27 | 26 | — | shear tests in place |
| Weathered Darrington Phyllite | 39 | 7 | — | shear tests in place |
| Quaternary glacial sediments | 29 | 20 | 20 | the envelope fit |
| Intact hard sedimentary rock, e.g. sandstone (Hoek & Bray 1977) | 35–45 | 10 000–30 000 | — | laboratory |
| Intact soft sedimentary rock, e.g. shale or coal (Hoek & Bray 1977) | 25–35 | 1 000–20 000 | — | laboratory |

Bigot-Cormier & Montgomery 2007 quote the Science paper's back-calculated cohesions as **26–150 kPa** [2].

**Rock mass against intact rock [S].**
- The back-calculated cohesions are 10² to 10³ times below intact-rock values.
- Terzaghi's (1962) intact vertical cliff, H = q_u/γ, would stand 5 000 m high in 100 MPa sandstone.
- The fitted values match shear tests on the formations' **weakest, fractured members**: the Santa Cruz fractured shale at
  20°/69 kPa against the envelope's 20°/60 kPa. "The weak portions of hillslopes control rock mass strength."
- Bedding that dips out of the slope lowers both values (17°/120 kPa against 21°/150 kPa).
- The thesis gives no law from intact to rock-mass strength.

**Another body [S].** Bigot-Cormier & Montgomery 2007 applied the same equation in Valles Marineris on Mars, with
g = 3.72 m/s² and MOLA profiles.
- They found c = 0.7–2.3 MPa and φ = 8–10°.
- A basalt wall at ρ = 3 300 kg/m³ fits at 2.1 MPa and 9°.
- This is 1–2 orders of magnitude above the Earth back-calculations. The authors attribute the gap to fewer
  discontinuities or a different material, not to g.

**Worked heights [A].**

| Case | 25° | 30° | 35° | 45° | 90° |
|---|---:|---:|---:|---:|---:|
| Santa Cruz (c 60 kPa, φ 20°, γ 20 kN/m³) | 1 252 m | 371 m | 190 m | 85 m | 17 m |
| Chuckanut (c 150 kPa, φ 21°, γ 25 kN/m³) | 3 887 m | 910 m | 433 m | 183 m | 35 m |

**Confidence.**
- The equation and its assumptions: [S].
- The values: [S], from the thesis that underlies the Science paper.
- The Science paper's own table: not read.

**For the game.** H_c ∝ c/(ρg). A body with g_b holds H_c·g_E/g_b for the same c, φ and ρ, which gives one table per rock
and per body.

With Earth's back-calculated sedimentary values, φ_mass is 17–21°. So a hillslope **taller than H_c(35°)** cannot stand
even at the soil's 35°: about 190 m for Santa Cruz rock and 430 m for Chuckanut rock. This is the "limit to relief" in the
paper's title. The cliff law permits steep rock where a slope is short, and it caps relief where a slope is tall.

---

## 2. Selby 1980 / 1993: the rock mass strength (RMS) rating and "strength equilibrium" slopes

**Citations.**
- Selby, M. J. (1980). A rock mass strength classification for geomorphic purposes: with tests from Antarctica and New
  Zealand. *Z. Geomorph.* 24(1), 31–51. No DOI.
- Selby, M. J. (1982). Controls on the stability and inclinations of hillslopes formed on hard rock. *ESPL* 7, 449–467.
  doi:10.1002/esp.3290070506.
- Selby, M. J. (1993). *Hillslope Materials and Processes*, 2nd ed. Oxford University Press.

None of the three was read. The rating table was read as reproduced in Schmidt 1994, Table 4-1 [S of the reproduction].

**The rating (Selby 1980, as reproduced) [2].** The rating is the sum of seven parameters, at most 100. Each column runs
from very strong to very weak.

| Parameter | Very strong | Strong | Moderate | Weak | Very weak |
|---|---:|---:|---:|---:|---:|
| Intact strength (Schmidt hammer) | 20 | 18 | 14 | 10 | 5 |
| Weathering (unweathered to completely) | 10 | 9 | 7 | 5 | 3 |
| Joint spacing (>3 m; 3–1 m; 1–0.3 m; 0.3–0.05 m; <0.05 m) | 30 | 28 | 21 | 15 | 8 |
| Joint orientation | 20 | 18 | 14 | 9 | 5 |
| Joint width (<0.1; 0.1–1; 1–5; 5–20; >20 mm) | 7 | 6 | 5 | 4 | 2 |
| Joint continuity and infill | 7 | 6 | 5 | 4 | 1 |
| Groundwater outflow | 6 | 5 | 4 | 3 | 1 |
| **Class bounds of the total** | **100–91** | **90–71** | **70–51** | **50–26** | **<26** |

Schmidt's Table 4-2 maps the intact-strength rating to unconfined compressive strength (UCS):

| UCS (MPa) | Rating |
|---|---:|
| < 25 | 5 |
| 25–50 | 10 |
| 50–100 | 14 |
| 100–200 | 18 |
| > 200 | 20 |

**The slope against the rating [2].**
- Selby 1980 reports r = 0.88 between RMS and outcrop slope, with a **standard error of 5.1°** for estimating slope from
  RMS (as quoted by Schmidt 1994). Selby's slopes were steep (over 30°) and prone to rockfall.
- **Selby's regression coefficients were not obtained at source.** One review says the best-fit line gives −74° at
  RMS 25, so the linear envelope is meaningful only for strong rock.
- Moon 1984 (*ESPL* 9:189–193, doi:10.1002/esp.3290090210) subdivided the intact-strength and spacing scales. It refit
  the envelope on southern African data with statistical confidence limits.
- Abrahams & Parsons 1987 (*ESPL* 12:631–635, doi:10.1002/esp.3290120606) regressed **RMS on θ** over all 268 published
  slopes and defined the envelope as the 95 % confidence limits.
- Banks 2005 (*IJRMMS* 42:440–449, doi:10.1016/j.ijrmms.2004.11.005) gives, from Selby's data:
  **Basic RMR₈₉ = 0.414·S + 51.5** (r = 0.875), so S = (RMR₈₉ − 51.5)/0.414 [A]. It is valid for mature outcrops at
  strength equilibrium.
- A 2001 *Engineering Geology* study at Huntly, New Zealand, and a Ruahine Range study (*Can. Geotech. J.*,
  doi:10.1139/t08-019) found that the classifications predict slope poorly in weak rock [2].

**Confidence.** [2] throughout; the regression constants are unverified.

**For the game.** Only the intact strength is a fact the game holds, and it is worth 20 of the 100 points. The other
parameters are field observations: spacing (30 points), orientation (20), weathering (10), width, continuity and water.
The "weathered rock face" kind maps to the weathering parameter. **RMS is an empirical classification, not a law, and it
gives no c or φ.**

---

## 3. Hoek–Brown: rock-mass equivalent c′ and φ′ from intact strength, m_i and GSI

**Citations.**
- Hoek & Brown 1997, *IJRMMS* 34(8):1165–1186, doi:10.1016/S1365-1609(97)80069-X [S, the rocscience copy].
- Hoek, Carranza-Torres & Corkum 2002, *Hoek–Brown failure criterion – 2002 edition*, Proc. NARMS-TAC 1:267–273, no DOI
  [S].
- Hoek & Brown 2019, *JRMGE* 11:445–463, doi:10.1016/j.jrmge.2018.08.001 [S].
- Hoek, *Practical Rock Engineering*, ch. 11 "Rock mass properties" [S].

**The 2002 equations [S].** Stresses are in MPa. The disturbance D runs from 0 (undisturbed rock) to 1 (very disturbed:
heavy blasting and stress relief).

    σ1′ = σ3′ + σci·(mb·σ3′/σci + s)^a
    mb  = mi·exp((GSI − 100)/(28 − 14D))
    s   = exp((GSI − 100)/(9 − 3D))
    a   = 1/2 + (e^(−GSI/15) − e^(−20/3))/6
    σc,mass = σci·s^a                     σt,mass = −s·σci/mb
    φ′ = asin[ 6a·mb·(s + mb·σ3n)^(a−1) / ( 2(1+a)(2+a) + 6a·mb·(s + mb·σ3n)^(a−1) ) ]
    c′ = σci·[(1+2a)s + (1−a)·mb·σ3n]·(s + mb·σ3n)^(a−1)
         / ( (1+a)(2+a)·√(1 + 6a·mb·(s + mb·σ3n)^(a−1) / ((1+a)(2+a))) )
    σ3n = σ′3max/σci
    σ′cm = σci·[mb + 4s − a(mb − 8s)]·(mb/4 + s)^(a−1) / (2(1+a)(2+a))      (the "global" rock-mass strength)
    slopes:  σ′3max/σ′cm = 0.72·(σ′cm/(γH))^(−0.91)                         (fitted on Bishop circular analyses)
    Em (GPa) = (1 − D/2)·√(σci/100)·10^((GSI−10)/40)                        (for σci ≤ 100 MPa)

Through the slope law, **γ = ρg and the slope height H enter c′ and φ′**. So the equivalent Mohr–Coulomb pair depends on
the body's gravity as well as on the rock.

My implementation reproduces the paper's worked example exactly [A]. With σci 50 MPa, mi 10, GSI 45 and γ 0.027 MN/m³:
- a tunnel at D = 0 gives 47.16° and 0.58 MPa;
- a 100 m slope at D = 1 gives 27.61° and 0.35 MPa.

**Intact strength from tension [S].** Hoek & Brown 2019, Eq. 8, an interim fit to four data sets:

    σci/|σt| = 0.81·mi + 7

The data sets are a granite (224 MPa, mi 32.4, ratio 32), a granite aplite (600 MPa, 18.8, 22.2), Berea sandstone
(95.5 MPa, 9.65, 14.9) and Webtuck dolomite (125.5 MPa, 10.6, 14.4).

The paper rejects the **Brazilian test** as a direct tensile test. Perras & Diederichs 2014 (*Geotech. Geol. Eng.*
32:525–546, doi:10.1007/s10706-014-9732-0; abstract only [2]) give the direct strength as DTS = f·BTS, with f ≈ 0.9 for
metamorphic, 0.8 for igneous and 0.7 for sedimentary rock.

Cai 2010 (*RMRE* 43:167–184, doi:10.1007/s00603-009-0053-1) [2] gives the same ratio, about mi when it exceeds 8.

**m_i by rock type [S].** The table reads "value ± spread", with estimates in parentheses. The 2007 column is Hoek,
*Practical Rock Engineering* ch. 11, Table 3. The 1997 column is Hoek & Brown 1997, Table 2.

| Rock | mi (2007) | mi (1997) |
|---|---|---|
| Granite | 32 ± 3 | 33 |
| Granodiorite | (29 ± 3) | (30) |
| Gabbro | 27 ± 3 | 27 |
| Diorite | 25 ± 5 | (28) |
| Basalt | (25 ± 5) | (17) |
| Andesite | 25 ± 5 | 19 |
| Dolerite | (16 ± 5) | (19) |
| Gneiss | 18 ± 5 as printed; other editions give 28 ± 5 | 33 |
| Schist | 12 ± 3 | 4–8 |
| Phyllite | (7 ± 3) | (10) |
| Slate | not extracted from the 2007 copy | 9 |
| Marble | 9 ± 3 | 9 |
| Quartzite | 20 ± 3 | 24 |
| Migmatite | (29 ± 3) | (30) |
| Sandstone | 17 ± 4 | 19 |
| Siltstone | 7 ± 2 | 9 |
| Greywacke | (18 ± 3) | (18) |
| Shale | (6 ± 2) | — |
| Claystone | 4 ± 2 | 4 |
| Marl | (7 ± 2) | — |
| Micritic limestone | (9 ± 2) | 8 |
| Sparitic limestone | (10 ± 2) | (10) |
| Crystalline limestone | (12 ± 3) | — |
| Dolomite | (9 ± 3) | — |
| Gypsum | 8 ± 2 | 16 |
| Anhydrite | 12 ± 2 | 13 |

The gneiss row printed in the 2007 copy read here is unverified.

For foliated or bedded rock, the values hold for loading normal to the weakness plane. Phyllite's UCS changes about five
times with the direction of loading.

**GSI is a field observation, not a law of lithology [S].**
- Marinos, Marinos & Hoek 2005 (*BEGE* 64:55–65, doi:10.1007/s10064-004-0270-5) say it is "not meaningful to attempt to
  assign a precise number". GSI should be given as a range. Low-strength sedimentary rocks under stable conditions read
  **40–60**. Weathering shifts GSI right and lowers σci and mi.
- Hoek's chapter 11 says GSI must come from the charts. The older routes through RMR (GSI = RMR₈₉′ − 5, or RMR₇₆′) are
  unreliable for poor rock.
- The chart's structure classes run from intact or massive down to laminated or sheared. Their numbers are in figures
  that were not extracted.
- **The quantified form** (Hoek, Carter & Diederichs 2013, ARMA 13-672 [S]) is **GSI = 1.5·JCond₈₉ + RQD/2**, checked
  against one tunnel data set and labelled "proposed".
  - JCond₈₉ runs 0–30 (Bieniawski 1989). It rates a joint's persistence, aperture, roughness, infill and weathering.
  - RQD comes from the joint frequency λ (per metre): **RQD = 100·e^(−0.1λ)·(0.1λ + 1)** (Priest & Hudson 1976, *IJRMMS*
    13:135–148, doi:10.1016/0148-9062(76)90818-4).
  - Or from the volumetric joint count: RQD = 110 − 2.5·Jv (Palmström 2005).

**Where HB applies [S].** HB 2019 says the method holds only where blocks are small against the slope. For example,
joints 3 m apart qualify a 100 m slope (about 1 000 blocks along it) but not a 15 m bench (about 25 blocks). Otherwise
failure is controlled by blocks and wedges, and HB must not be used.

**The chain on the game's rocks [A].**

σci is computed as 0.8·T·(0.81·mi + 7) for igneous rock, 0.9·T·(…) for metamorphic and 0.7·T·(…) for sedimentary. The
results:

| Rock | σci (MPa) |
|---|---:|
| Granite | 263 |
| Basalt | 262 |
| Sandstone | 73 |
| Limestone | 60 |
| Marble | 90 |
| Slate | 91 |
| Shale | 25 |

These sit inside the handbooks' UCS ranges.

Then c′ and φ′ for a 300 m slope on Earth, at D = 0:

| Rock | GSI 30 | GSI 70 |
|---|---|---|
| Shale | 0.61 MPa / 22.5° | 1.50 MPa / 33.2° |
| Sandstone | 1.3 MPa / 39° | 3.0 MPa / 50° |
| Granite | 2.7 MPa / 53° | 6.6 MPa / 62° |

- **Every case at D = 0 and GSI ≥ 10 gives c′ ≥ 0.3 MPa**, which is 2–100 times the landscape values in item 1.
- Searching GSI from 1 to 100 and D from 0 to 1 finds **no pair that gives Santa Cruz's 60 kPa / 20°**. At φ′ ≈ 20°, the
  HB cohesion is 3–6 times too high.
- On Mars (g = 3.72), the same rock gives a lower c′ and a higher φ′. For example, granite at GSI 50 goes from
  4.0 MPa / 58° to 2.4 MPa / 64°.

**Confidence.** The equations, the m_i tables and Eq. 8 are [S]. The Brazilian factor is [2].

**For the game.**
- σci and mi are lawful material facts per rock kind: a law of T, plus one measured constant per lithology.
- **GSI (or JCond₈₉ with λ) and D are field observations with no law.**
- HB's c′ and φ′ are engineering-scale values. At hillslope scale they overpredict.

---

## 4. Neely, DiBiase et al. 2019: the bare rock's critical slope against fracture density

**Citations.**
- Neely, A. B., DiBiase, R. A., Corbett, L. B., Bierman, P. R. & Caffee, M. W. (2019). *EPSL* 522, 186–197.
  doi:10.1016/j.epsl.2019.06.011 [S, the NSF PAR manuscript].
- DiBiase et al. 2023, *GRL* 50, e2023GL104392, doi:10.1029/2023GL104392 [S; read in
  `docs/investigation/2026-11-05/point_laws_sources.md`].

**Findings [S].**
- **No equation relates S_c,rock to fracture density.** S_c,rock is extrapolated from a linear fit of bare-rock share
  against catchment-mean slope, to a share of 1.
- The fit gives **49° in the San Gabriel Mountains (SGM)** (r² 0.81) and **57° in the northern San Jacinto Mountains
  (NSJM)** (r² 0.73).
- Both ranges are the same tonalite and granodiorite under a similar climate.
- Fractures are **5× denser in the SGM** (DiBiase, Rossi & Neely 2018, *Geology* 46:399–402, doi:10.1130/G40006.1, not
  read). SGM cliffs are fractured at decimetre scale; NSJM cliffs at metre scale.
- At the 15 m scale, soil-mantled ground averages 37° and 39°, and bare rock 45° and 48°. The soil threshold
  (S_c = 45°) is the same in both ranges.
- Even the fastest catchments keep soil on 30–50 % of their hillslopes.
- The link to rock strength is through DiBiase et al. 2018, as Neely quotes it [2]: a Culmann analysis of individual
  cliffs gives the NSJM's steepest cliffs **3× the effective cohesion** of the eastern SGM's.
- The model fits assume a hillslope length L_H = 100 m.
- DiBiase 2023's Eq. 4 is the linear ramp from S* = 35° to S_c,rock, with S_c,rock = 50° and S_rock,0 = 42°.

**A Culmann reading of the two angles [A].** At a ridge-to-channel relief H, c = ρgH·[1 − cos(β − φ)]/(4 sin β cos φ),
with ρ = 2 650 kg/m³:

| H | φ | c at 49° | c at 57° | Ratio |
|---|---:|---:|---:|---:|
| ≈ 115 m (L_H 100 m at 49°) | 30° | 62 kPa | 112 kPa | 1.8 |
| ≈ 115 m | 35° | 36 kPa | 79 kPa | 2.2 |
| ≈ 115 m | 40° | 16 kPa | 51 kPa | 3.2 |
| 300 m | 35° | 94 kPa | 207 kPa | 2.2 |

One (β, H) pair cannot fix both c and φ; Schmidt & Montgomery fitted an envelope over many slopes for that reason.

**Confidence.** [S] for Neely and DiBiase 2023. [2] for the 3× cohesion.

**For the game.** S_c,rock need not be its own constant. It is the cliff law's angle at the hillslope's relief,
S_c,rock = β_c(H_hillslope; c, φ, ρ, g). Neely's 49° and 57° then become two Earth checks of c and φ at two fracture
densities, and the ramp's top moves with g by the same law.

---

## 5. Intact strength to rock-mass strength without a field GSI; joint spacing per lithology

- **No published law found.** Nothing maps intact tensile strength or UCS to a hillslope-scale rock-mass c and φ without
  a fracture state, whether GSI, RQD with JCond, the RMS spacing, or seismic velocity.
- **Size effect [S]** (Hoek & Brown 1980, read in Hoek & Brown 1997 Eq. 5): σc,d = σc50·(50/d)^0.18, with d in mm.
  - It is a law for intact specimens.
  - In jointed coal the strength stops changing above about 1 m.
  - Hoek states that rock-mass strength is constant once the blocks are small against the structure.
  - Extrapolated to 16 m it gives 0.35, and to 100 m 0.25 [A]. That extrapolation is outside its data and gives
    MPa-scale values, still far above the landscape values.
  - Lac du Bonnet granite in place is about 70 % of its laboratory strength (Martin & Chandler, in Hoek 1997 [S]).
- **Joint spacing to the quantities HB reads [S].** The Priest & Hudson RQD(λ), Palmström's RQD(Jv) and
  GSI = 1.5·JCond₈₉ + RQD/2 (item 3). Cai & Kaiser 2006 also give a fitted surface [2]:
  GSI = (26.5 + 8.79·ln Jc + 0.9·ln Vb)/(1 + 0.0151·ln Jc − 0.0253·ln Vb), with the block volume Vb in cm³.
- **Spacing per lithology [2].**
  - In layered sedimentary rock, opening joints saturate at a spacing about equal to the **mechanical layer
    thickness**: a spacing-to-thickness ratio of 0.8–1.2 (Bai & Pollard 2000, *J. Struct. Geol.* 22:43–57,
    doi:10.1016/S0191-8141(99)00137-6; abstract read).
  - No published typical joint spacing per lithology was found for granite, basalt, limestone or marble.
  - The evidence is that tectonic and near-surface history sets the fracture density, not the rock: 5× within one
    granitoid (Neely and DiBiase).
  - Molnar, Anderson & Anderson 2007 (*JGR* 112:F03014, doi:10.1029/2005JF000433; not read) propose the "tectonic rock
    crusher".
- **Seismic velocity as the integrated measure [S]** (Clarke & Burbank 2010, *EPSL* 297:577–586,
  doi:10.1016/j.epsl.2010.07.011):
  - Fiordland granite and gneiss: laboratory P-wave speed **4.0 km/s**.
  - Southern Alps schist and greywacke: **2.3 km/s**.
  - Both fall to **0.9–1.0 km/s** at the surface (78 % and 57 % reductions).
  - Both have a modal slope of **~32°**. Their equal surface rock-mass strength comes from unequal fracturing, so intact
    strength did not predict it.
- **Burial and diagenesis [2]** (Townsend, Clark & Zekkos 2021, *JGR-ES* 126:e2020JF005694,
  doi:10.1029/2020JF005694): rock-mass shear-strength profiles from the Schmidt hammer and GSI resolve **differences**
  of 0.2–5 MPa between young clastic rocks. Strength follows maximum burial depth, and 0.3–1.5 MPa follows the erosion
  rate. "Lithology alone is unlikely to adequately capture the role of rock strength".

**For the game.** The beds' 20–80 m "sediment" draw is a formation scale, not the mechanical layer that sets joint
spacing. A fracture-density field could come lawfully from the macro world's tectonic history (belts against cratons),
but no published quantitative law maps strain to spacing.

---

## 6. Published limits of relief and slope against rock type

- **Burbank et al. 1996** (*Nature* 379:505–510, doi:10.1038/379505a0; not read): along the Indus, rivers incise bedrock
  at 2–12 mm/yr, yet mean hillslope angles stay the same — threshold hillslopes. The ~32° commonly quoted for them is
  [2].
- **Montgomery 2001** (*AJS* 301:432) [S]: mean slopes in the core of the Olympic Mountains are uniformly 28–32° over
  strong gradients in exhumation rate.
- **Montgomery & Brandon 2002** (*EPSL* 201:481–489, doi:10.1016/S0012-821X(02)00725-2) [S]:
  - In the Olympics: E = E₀ + K·S/(1 − (S/S_c)²), with **S_c = 40°**, E₀ 0.05 mm/yr and K 0.6 mm/yr. S is the mean slope
    in a 10 km window on a 10 m grid.
  - S = 4 + 0.014·R_z, with S in degrees and R_z in metres (R² 0.81).
  - Globally: E = E₀ + K·R_z/(1 − (R_z/R_c)²), with **R_c = 1 500 m**, K 2.5·10⁻⁴ mm/yr per metre and E₀ 0.01 mm/yr. The
    authors say "landscape-scale material strength variations control R_c".
  - As a power law: E = 1.4·10⁻⁶·R_z^1.8.
  - Active belts hold a mean local relief of 1 000–2 000 m.
- **Korup 2008** (*GRL* 35:L11402, doi:10.1029/2008GL034157; abstract [2]): New Zealand's greywacke and schist ranges
  share one peak in hillslope inclination across order-of-magnitude contrasts in uplift and rain. The peak is
  "diagnostic of rock type", as hillslopes adjust to rock-mass strength.
- **Clarke & Burbank 2010** [S]: modal slopes of ~32° in two very different lithologies. "The weakest unit within the
  rock mass typically governs threshold angles". The fracture density at the surface sets the threshold angle, and the
  depth of fracturing sets landslide depth: about 15 m in Fiordland and about 50 m in the Southern Alps.
- **Townsend, Gallen & Clark 2020** (*JGR-ES* 125:e2020JF005665, doi:10.1029/2020JF005665; abstract [2]): Culmann fitted
  to ridge-to-channel height and gradient over ~10 km² catchments in young clastic rocks (Topatopa Mtns., California):
  - **c 3–60 kPa, φ 24–44°**;
  - a Newmark inversion of coseismic landslides gives 6–30 kPa;
  - strength rises with maximum burial depth.
- **Gallen, Clark & Godt 2015** (*Geology* 43:11–14, doi:10.1130/G36080.1): Culmann applied to coseismic landslides;
  values not read.
- **Schultz 2002** (*GRL* 29(19), doi:10.1029/2002GL015728; abstract [2]): MOLA slopes with the rock mass rating (RMR)
  give Valles Marineris wall rock an RMR of 50–65 and interior deposits 30–55.

**For the game.** Every source agrees that the hillslope-scale strength is the rock **mass**'s, set by its fractures and
its weakest bed. Intact rock does not set it.

---

## Verdict: the most lawful chain from what the game holds to each rock kind's c and φ

**1. The law (no knob).** H_c(β) = 4c·sin β·cos φ / (ρg[1 − cos(β − φ)]).
- ρ is the rock's density, a material fact.
- g is the body's own, so the law moves with the body by itself.
- S_c,rock in DiBiase 2023's ramp follows from it as β_c at the hillslope's relief, so the ramp's top needs no constant
  of its own (item 4).
- Interbedded hard and soft beds read the **weakest bed**'s c and φ, and bedding dipping out of the slope lowers both
  (item 1). This is how the beds the game holds enter.
- Where the joint spacing approaches the slope's height (a massive hard bed), the continuum c and φ do not apply. Failure
  is controlled by blocks and wedges (HB 2019).

**2. Intact strength is lawful but does not decide the result.** σci = f·T_Braz·(0.81·mi + 7).
- **Earth calibrations:** the measured T per rock (Sklar & Dietrich 2001 and the handbooks), mi per lithology (Hoek's
  table), f per rock class (Perras & Diederichs 2014), and Eq. 8's two constants (four data sets, "interim").
- These are material facts, legitimate in the T9 sense.

**3. From intact rock to the rock mass there is NO LAW.** Every published bridge reads a field-observed fracture state:
HB's GSI and D, the quantified GSI's λ and JCond₈₉, Selby's spacing, orientation and weathering, or a seismic velocity.
- Fracture density varies 5× within one granitoid (Neely and DiBiase).
- Strong and weak rocks reach equal mass strength by unequal fracturing (Clarke & Burbank).
- Even taking HB at face value, at matched φ it overpredicts landscape cohesion ≥ 3× (item 3).
- **The fracture state of a rock mass is the item without a law.**

**4. So the lawful form available today is law plus a named Earth calibration.**
- Use Culmann with **rock-mass c and φ back-calculated from Earth's own landscapes**, per lithology class, each a named
  interim with its body. This is exactly Schmidt & Montgomery's method.
- **Published per class:**

| Class | c | φ | Source |
|---|---|---|---|
| Sedimentary, interbedded shale/siltstone/sandstone | 60–150 kPa | 17–21° | Santa Cruz; Chuckanut |
| Young clastic rocks | 3–60 kPa | 24–44° | Townsend 2020 |
| Weathered rock face | 7 kPa | 39° | weathered phyllite, outcrop shear tests |
| Granitoid | 3× between dense and sparse fracturing (DiBiase 2018); about 36–207 kPa at φ = 35° by the inversion in item 4 [A] | — | — |

- **Not found in this research:** landscape back-calculated c and φ for basalt, limestone, marble, gneiss, slate,
  quartzite or salt on Earth. For those rocks either a source is still owed, or HB would have to stand in, and that
  needs an assumed GSI and D, a knob.
- Neely's 49° and 57° can serve as the granitoid calibration's two checks.

**5. Other bodies.**
- Culmann carries g exactly.
- Carrying Earth's c and φ to another body assumes they do not depend on stress level. HB's curvature says they do
  (lower c′, higher φ′ at lower g; item 3), and gives a lawful correction only once a GSI is fixed.
- Mars's one back-calculation (0.7–2.3 MPa, 8–10°) does not fit Earth's set, and its authors blame the material, not g.

**6. Calibrations and absences, named.**

*Only Earth calibrations:*
- c and φ per class (Schmidt & Montgomery; Townsend; DiBiase 2018);
- T per rock; mi per rock; f per rock class; the 0.81 and 7 of Eq. 8;
- the 0.72 and −0.91 of HB's slope law, and the 28/14 and 9/3 of the GSI exponents;
- RQD(λ)'s 0.1;
- S* = 35°, and 49° and 57° (or 50°);
- Selby's envelope (r 0.88, SE 5.1°; coefficients unverified).

*No law:*
- the rock mass's fracture state (GSI, joint spacing, JCond, D);
- the mechanical layer thickness of the game's beds;
- the weathering grade of a rock face;
- the dependence of c and φ on stress level across bodies, outside the HB route.

**7. The consequence for the build.**
- With Earth's sedimentary values, φ_mass (17–21°) lies **below** the soil threshold of 35°. Rock steeper than 35° is
  lawful only where a slope's relief is under H_c(35°): about 190 m for Santa Cruz rock and 430 m on Earth for Chuckanut
  rock [A].
- Taller hillslopes are capped by the cliff law **under** 35°, by deep-seated landsliding. This is Schmidt & Montgomery's
  "limit to relief".
- The bench should show both sides of the law. Short faces stand steeper than soil; tall slopes lie lower than it.
