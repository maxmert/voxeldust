# B238 literature check: transform spacing, ultraslow ridges, trench arcs, rift obliquity

A read-only check for `docs/investigation/2026-11-11/plate_boundary_shape_sources.md` §2 and §7, done 2026-11-18. No repository
file was edited.

**Marks.**
- [S] means read at the source. "[S-abs]" is the abstract as deposited by the publisher (Crossref or PubMed record) or as shown
  on the publisher's or institution's record page. "[S-full]" is the paper's full text.
- [2] means secondary; the source is named.
- [M] means from memory.
- [A] means my own arithmetic.

**Access notes.** Wiley/AGU, Nature and ResearchGate returned 403 or a login redirect to this fetcher. Sandwell's own site
`topex.ucsd.edu` and `igppweb.ucsd.edu` refused the connection or timed out from this machine. So Sandwell (1986), Tovish &
Schubert (1978), Dick et al. (2003) and Schellart (2010) were read as abstracts only. Several full texts came from other hosts
and were read in full: Mahadevan 2010 (co-author's page), Jarrard 1986, Schellart 2007, Brune 2018, Püthe & Gerya 2014,
Gerya 2010, Gerya 2012, Ren 2022, Choi & Gurnis 2008 and Haxby & Parmentier 1988.

---

## Q1. Sandwell 1986: full or half rate? The scatter? What "maximum 10 Myr" means

**Citation.** Sandwell, D. T. (1986), Thermal stress and the spacings of transform faults, JGR 91(B6):6405–6417,
doi:10.1029/JB091iB06p06405. Abstract read via the Crossref record (`api.crossref.org/works/10.1029/JB091iB06p06405`) [S-abs].

**What the abstract states [S-abs], verbatim:**
- "Analysis of these data show spacings between transform faults W increase linearly with spreading rate ν (W/ν = 6.28 m.y.)."
- "This linear correlation is explained by a thermoelastic model of a cooling strip of lithosphere spreading at a rate ν."
- "Stresses are zero at the ridge and increase as (age)½ to a maximum value at an age of W/4ν. All stress components are small
  for ages greater than W/ν."
- "When the transform spacing is large compared with the spreading rate (W/ν > 100 m.y.) thermal stresses exceed the strength
  of the lithosphere for ages between 0 and 30 Ma."
- "The observed maximum ratio of transform spacing to spreading rate (W/ν = 10 m.y.) results in low thermal stresses that only
  exceed the strength of the lithosphere for ages less than 1 Ma."
- The data: "major ridge‑transform intersections along five spreading ridges", namely the MAR, the EPR, the Chile Rise, the
  Pacific‑Antarctic Rise and the SE Indian Ridge, located from bathymetric charts plus satellite altimeter profiles.

**Answers.**
1. **Full or half rate: STILL OPEN.** The abstract never says which.
   - Haxby & Parmentier 1988 (JGR 93(B6):6419) uses U = "the half-spreading rate" for its own model [S-full]. It does not
     state Sandwell's convention.
   - Choi & Gurnis 2008, Choi's Caltech thesis, Gerya 2010, Gerya 2012 and Ren et al. 2022 cite Sandwell 1986 [S-full] but
     never quote ν's convention.
   - Two indicators point opposite ways:
     - **Toward half [A].** The model's ν turns distance into age ("a maximum value at an age of W/4ν"). That is natural only
       if ν is the strip's own speed away from the axis, i.e. the half rate.
     - **Toward full [A + M].** On the EPR, the segment from the Garrett transform (13.5° S) to the Easter microplate
       (~23° S) is ~1 050 km long at ~150 mm/yr full [M]. That gives W/ν ≈ 7 Myr on the full rate but ≈ 14 Myr on the half
       rate, above the stated observed maximum of 10. Sandwell may have counted smaller offsets there, so this is weak.
   - **Cure:** read Sandwell's data section and table. The paper is on `topex.ucsd.edu` (unreachable from here) and AGU (free
     to read after 24 months [M], but blocked to this fetcher).
2. **The observed scatter: NOT STATED in the abstract.** The only spread figure is the observed maximum, 10 Myr against the
   6.28 Myr mean, i.e. 1.59× the mean [A]. No lower bound and no standard deviation are given.
   - Interim proxy [2]: Macdonald, Scheirer & Carbotte 1991 (Science 253:986), as quoted by Choi & Gurnis 2008 (EPSL 269:259,
     §1) [S-full of Choi & Gurnis]: first-order segments "have an average length of 600±300 km along fast (>6 cm/yr)
     spreading ridges and 400±200 km for slow (<6 cm/yr) spreading ridges". That is a ±50 % relative spread. Macdonald's own
     abstract [S-abs, Crossref] gives no numbers.
3. **What "maximum 10 Myr" means [S-abs].** It is the largest W/ν ratio OBSERVED in Sandwell's data, i.e. the longest
   transform-free segment relative to its rate. It is not a model bound. The model's bound is far above it: W/ν > 100 Myr
   would let the stresses exceed the strength for ages 0–30 Ma. At the observed 10 Myr they exceed it only below 1 Ma.

**What the law gives the game [A].** At 50 mm/yr full rate:

| Reading | Mean W (6.28 Myr) | Observed maximum (10 Myr) |
|---|---|---|
| ν = full rate | 314 km | 500 km |
| ν = half rate | 157 km | 250 km |

**Later re-measurements and limits on the law.**
- **Sandwell & Smith 2009**, JGR 114:B01411, doi:10.1029/2008JB006008 [S-abs, Crossref]: "For rates less than about 60 mm/a
  the typical ridge segment is 50–80 km long while it increases dramatically at higher rates (100–1000 km). This transition
  spreading rate of 60 mm/a also marks the transition from axial valley to axial high."
  - These segments are all offsets seen in gravity, not only transforms.
  - The abstract does not state the rate convention. 60 mm/yr is the standard FULL-rate axial valley/high transition, e.g.
    Gerya 2012 "slow-spreading ridges (less than 50 mm/yr full spreading rate)" [S-full], and Püthe & Gerya 2014 [S-full]
    (curved ridges "≥60 mm/yr", full) [2 for the convention].
  - **Note: this is a step, not a line** (short segments below 60 mm/yr, long above). It is not obviously the same as
    Sandwell's linear law.
- **Naar & Hey 1989**, Geology 17:420 [S-abs, USF Digital Commons record msc_facpub/2233]: "Oceanic transform faults with slip
  rates greater than ∼145 km/m.y. do not currently exist along the East Pacific Rise where sea-floor spreading rates range from
  145 to 160 km/m.y." Offsets there are "microplates, propogating rifts, or overlapping spreading centers" (sic). The rates are
  full (an orthogonal transform slips at the full rate).
  - **A fast-end limit for G4 that the study does not have yet: no transforms above ~145 mm/yr.**
- **Gerya 2010**, Science 329:1047 [S-full]:
  - The models span 1.9–7.6 cm/yr full ("0.95 to 3.8 cm/year half rates").
  - "Transform faults may preferably grow within a certain range of slow to intermediate spreading rates."
- **Gerya 2012**, Tectonophysics 522–523:34 [S-full] lists "What controls geometry of mid-ocean ridges and spacing, offsets and
  orientation of transform faults?" as an OPEN question. So no later law has replaced Sandwell's.
- **Püthe & Gerya 2014**, Gondwana Res. 25:270 [S-full], 3-D models, full rates:
  - (a) alternating magmatic/amagmatic sections at ≈10 mm/yr;
  - (b) transient asymmetric features at ≈20;
  - (c) stable orthogonal ridge–transform patterns at ≈40;
  - (d) stable curved ridges at ≥60 mm/yr.
  - The upper limit in the models (~60) is far below nature's 145 (their §5). They do not measure spacing.
- **Ren, Geersen & Grevemeyer 2022**, GRL 49:e2021GL096170 [S-full, GEOMAR copy]:
  - About transform LENGTH (the offset), not spacing.
  - 94 transforms at 14.1–83.1 mm/yr. Classes: ultraslow 0–20, slow 20–50, intermediate 50–90 mm/yr, all full rates. Age
    offset = length / half rate.
  - Length 21–847 km, mean ~118 km. "Length, width and depth of OTFs scale systematically better with age-offset rather
    than spreading rate."
  - The text restates Sandwell 1986 as finding "only a weak correlation between transform length and spreading rate".
- **Choi & Gurnis 2008** [S-full] (the study's "Choi et al."): models crack spacing against crustal thickness and creep
  strength, not against rate. Their only rate statement is Sandwell's.

**Still unknown.** ν's convention, the per-ridge spacings, and the spread of W/ν. All three need Sandwell's full text.

---

## Q2. Dick, Lin & Schouten 2003: the ultraslow threshold

**Citation.** Nature 426:405–412, doi:10.1038/nature02128. Abstract read on PubMed (PMID 14647373) [S-abs].

**What the abstract states [S-abs], verbatim:**
- "New investigations of the Southwest Indian and Arctic ridges reveal an ultraslow-spreading class of ocean ridge that is
  characterized by intermittent volcanism and a lack of transform faults."
- "The ultraslow-spreading ridges usually form at full spreading rates less than about 12 mm yr(-1), though their
  characteristics are commonly found at rates up to approximately 20 mm yr(-1)."
- The amagmatic segments "can assume any orientation, with angles relative to the spreading direction ranging from orthogonal
  to acute".
- They "sometimes coexist with magmatic ridge segments for millions of years to form stable plate boundaries, or may displace
  or be displaced by transforms and magmatic ridge segments as spreading rate, mantle thermal structure and ridge geometry
  change."

**Answers.**
- **Rate convention: FULL rate [S-abs]. The thresholds:**
  - **~12 mm/yr full** — below it, the ultraslow class is the rule;
  - **up to ~20 mm/yr full** — the class's traits are common.
  - Restated as "less than 12–20 mm/yr" by Gerya 2012 [S-full] and as "<20 mm/yr" full by Püthe & Gerya 2014 [S-full].
- **The 12–20 mm/yr band is not "no transforms".**
  - The abstract itself says amagmatic segments "may displace or be displaced by transforms" [S-abs].
  - Ren et al. 2022 measured **8 transforms on the ultraslow Southwest Indian Ridge**, 91–438 km long; the slowest transform
    in their set is 14.1 mm/yr full [S-full].
- **Which ridges [S-abs]:** the Southwest Indian and Arctic ridges are named.
  - Their rates (Gakkel ~6–13 mm/yr full, SWIR ~14–16 mm/yr full) are [M]; the full paper was not reachable.
  - Gerya 2012 [S-full]: "transform faults are found in all above mentioned types of ridges, ultraslow ones excepted".
- **For G4 [A]:**
  - No transform below ~12 mm/yr full.
  - Between 12 and ~20 mm/yr, the source supports a mix of transforms and oblique amagmatic segments. A hard cut at 20 would
    contradict the SWIR's measured transforms.
  - The fast end is Naar & Hey's ~145 mm/yr (Q1).

**Still unknown.** The full paper's per-ridge rates, and whether it gives a share of transform against amagmatic offsets by
rate.

---

## Q3. Trench arc curvature against measurable quantities

### 3.1 Tovish & Schubert 1978

GRL 5(5):329–332, doi:10.1029/GL005i005p00329 [S-abs, Crossref].
- "We report data on the curvature RC, rate of subduction v_c and slab dip α for 28 convergent boundary segments of oceanic
  plates."
- "Slowly converging plates (v_c < 5 cm/yr) are associated with arcs having RC < 10°, while more rapidly converging plates
  produce arcs with RC ranging from 10° to greater than 90°."
- "Slab dip α is independent of v_c for v_c < 10 cm/yr … Slab dip and arc curvature are not correlated."

RC is an angular radius in degrees of arc; 1° = 111.2 km on Earth [A]. The paper's own 28-row table was not reachable.

### 3.2 Jarrard 1986

The reachable table of arc radii: Jarrard 1986, "Relations among subduction parameters", Rev. Geophys. 24(2):217–284,
doi:10.1029/RG024i002p00217 [S-full; scanned original at earthjay.com, `Jarrard_1986_Relations_Subd_Parameters.pdf`].

**From the text (pp. 221–222, 267):**
- "Radii of curvature for arcs are tabulated in Table 1; most have been determined by Tovish and Schubert [1978] and are not
  remeasured here."
- "Virtually all arc curvatures are convex with respect to the underthrusting plate."
- "The radius of curvature can be precisely determined for arcs if it is less than about 15° to 20°, but it is much less
  precise for arcs with large radii of curvature." Kurile–Kamchatka "may be a single arc with a radius of curvature of 15°, or
  it may be two arcs with radii of curvature of 60° to 90°."
- He uses log RC "because both the distribution of radii of curvature and uncertainties in individual RC's are approximately
  log normally distributed".
- Against dip: "R = 0.100 for DipS, R = −0.256 for DipD". Frank's relation "is clearly not a primary control on slab dip".

**Jarrard 1986 Table 1** (pp. 220–221) [S-full, transcribed from the page images]:
- RC is the arc radius in degrees.
- V_c is the convergence rate perpendicular to the trench in cm/yr, from Chase 1978a ("C").
- Age is the slab age at the trench in Ma.
- The upper-plate crust is C (continental), O (oceanic) or T (transitional).

| Zone | Crust | Age | V_c | RC | Zone | Crust | Age | V_c | RC |
|---|---|---|---|---|---|---|---|---|---|
| Aegean | C | … | 0.7 | 2 | Marianas | O | 155 | 6.0 | 8 |
| Makran | C | 97 | 3.7 | … | Izu-Bonin | O | 146 | 7.6 | 85 |
| Andaman | C | 72 | 2.1 | 7 | NE Japan | C | 130 | 9.9 | 11 |
| Sumatra | C | 55 | 6.2 | 22 | Kurile | C | 119 | 8.7 | 15 |
| Java | T | 138 | 8.2 | 39 | Kamchatka | C | 90 | 8.8 | 15 |
| N Sulawesi | O | 38 | 3.0 | 6 | C Aleutians | O | 54 | 6.0 | 14 |
| Sangihe | O | … | … | 7 | Alaska Pen. | C | 46 | 4.1 | 14 |
| Philippine | T | … | 4.6 | 18 | Alaska | C | 46 | 6.3 | … |
| Ryukyu | C | 49 | 3.0 | 14 | Cascades | C | 8 | 3.4 | 90 |
| SW Japan | C | 21 | 1.3 | 4 | SW Mexico | C | 15 | 5.9 | 15 |
| New Zealand | C | 98 | 3.3 | 50 | SE Mexico | C | 14 | 7.2 | 15 |
| Kermadec | O | 113 | 5.1 | 50 | Middle America | C | 23 | 6.5 | 10 |
| Tonga | O | 120 | 7.5 | 45 | Lesser Antilles | O | 68 | 3.7 | 5.5 |
| New Hebrides | O | 52 | (8.8) | 30 | Colombia | C | 15 | 6.8 | 173 |
| Solomon | O | 50 | 12.0 | 12 | Ecuador | C | 32 | 7.9 | 6 |
| New Britain | O | 50 | 4.3 | 6 | Peru | C | 45 | 8.2 | 19 |
| Palau | O | 31 | 0.6 | 3 | N Chile | C | 82 | 10.0 | 140 |
| Yap | O | 33 | 1.2 | 4.5 | C Chile | C | 48 | 9.8 | 10 |
| | | | | | S Chile | C | 26 | 9.7 | 55 |
| | | | | | Tierra del Fuego | C | 20 | 2.3 | 7 |
| | | | | | South Sandwich | O | 49 | 0.9 | 3 |

**Statistics of the 37 radii [A]:**
- Median 14°; range 2–173°.
- log10 mean 1.170, SD 0.476. So the geometric mean is 14.8° (~1 650 km), with a factor of ×/÷ 3.0. The 16–84 % range is
  4.9–44°.
- By convergence rate:
  - V_c < 5 cm/yr: n = 15, median 6°, geometric mean 8.2°, SD(log) 0.46.
  - V_c ≥ 5 cm/yr: n = 21, median 15°, geometric mean 23.4°, SD(log) 0.41.
  - r(log RC, V_c) = 0.51 (n = 36).
- r(log RC, slab age) = 0.23 (n = 34).
- Oceanic upper plate: median 7.5°; continental or transitional: median 15°.
- Five "slow" zones break Tovish & Schubert's < 10° rule in Jarrard's table: Ryukyu 14, Alaska Peninsula 14, Philippine 18,
  New Zealand 50 (taken as part of one Kermadec–NZ arc) and Cascades 90.

**For G5 [A]:** this is the measured set a named log-normal scatter "by convergence rate" could be drawn from. It is a
calibration, not a law, and Jarrard's caveats on large radii apply.

### 3.3 Schellart et al. 2007

Nature 446:308–311, doi:10.1038/nature05615 [S-abs, PubMed 17361181; S-full, copy at bio-nica.info].

**From the abstract:**
- Slab widths on Earth are 250–7 400 km.
- "Models with narrow slabs (≤1,500 km) retreat fast and develop a curved geometry, concave towards the mantle wedge side.
  Models with slabs intermediate in width (~2,000–3,000 km) are sublinear … Models with wide slabs (≥4,000 km) are nearly
  stationary in the centre and develop a convex geometry, whereas trench retreat increases towards concave-shaped edges."

**From the full text:**
- "Rollback-induced return flow produces concave trenches within ~800 km of slab edges."
- Nature: W < 1 600 km, 13 of 14 concave; 1 700–3 550 km, 4 of 6 sublinear; 4 400–7 850 km, 3 of 4 convex (their
  Supplementary Table 1).
- Retreat 6–16 cm/yr only within 1 200 km of an edge; under 2.0 cm/yr farther than 2 000 km.

**Answer: NO fit of curvature or radius against W.** The paper gives a three-class shape rule by slab width, plus
"concave within ~800 km of an edge". "Concave towards the mantle wedge" means bulging toward the incoming plate, the usual
island arc. "Convex" (wide slabs, e.g. the Bolivian orocline) bulges the other way.

### 3.4 Mahadevan, Bendick & Liang 2010

Tectonics 29:TC6002, doi:10.1029/2010TC002720 [S-full; copy at `staff.ustc.edu.cn/~hyliang/2010subduction.pdf`]. **The
formula exists**, but for the arc's LENGTH between syntaxes, not its radius.

1. **Viscous complete shell (§4).** The fastest-growing dimple has wavenumber k = 1/√(Rh). The text says: "with a
   characteristic wavelength λ = √(Rh)". At R = 6 371 km, h = 25 km this gives λ ≈ 400 km [A].
2. **Elastic or viscous shell on a thick foundation (§3 ¶16, §5 ¶26).**
   - The bending-strip width is W ~ (E_l h_l³/(K + S/R²))^(1/4), with K ~ E_m/H_m and S = E_l h_l.
   - For large R, W ~ (E_l h_l³ H_m/E_m)^(1/4). For small R, the width A ~ (R h_l)^(1/2).
   - "The wavelength of the buckles parallel to the cap edge is λ ∼ (E_l h_l³ H_m/E_m)^(1/4)." With viscosities 10²²–10²³ Pa s
     (plate), h_l = 25 km, H_m = 600–700 km and mantle 10¹⁹–10²⁰ Pa s this "yields λ ∼ 500 km, which is qualitatively
     consistent with terrestrial observations". My arithmetic over that range gives 180–560 km [A].
   - "Caps with long edges, such as the Pacific Rim from Alaska to the Marianas Trench, are divided into n ≈ L/s ≈ 1–5 arcs
     separated by narrow syntaxes."
   - ¶14: "In the linear approximation these values [segment length and forebulge width] are equal." Nonlinear localisation
     later narrows the forebulge "by an order of magnitude, while arc segment lengths … retain the linear length scale."
3. **Minimum plate length for free subduction (¶12):** L_min ~ (E h²/(Δρ g))^(1/3) ≈ 2 000 km (E ~ 0.7×10¹¹ Pa, h ~ 25 km,
   Δρ ~ 300 kg/m³). The upper bound L_max ~ 5×10⁴ km is larger than Earth.
4. **Arc or straight by plate age (¶27, ¶30):**
   - "All subduction on Earth with this curved form occurs in oceanic lithosphere greater than 50 Ma"; dip 49° ± 18° (1σ).
   - "All straight (and no arcuate) subduction on Earth occurs in oceanic lithosphere younger than 50 Ma old, such as Central
     America, Cascadia, and Chile"; dip 37° ± 16°.
   - The exception named is Tonga–Kermadec (¶34).
   - Arcs are "always concave away from spreading ridges and toward slabs" (¶32).
   - "We cannot exactly predict subduction zone shape or segment arrangement without knowing the complete initial
     conditions" (¶34).

**Not given:** the arc's radius of curvature. Note that Jarrard's table puts Colombia (15 Ma, 173°) and the Cascades (8 Ma,
90°) near straight, which fits the 50 Ma rule. Middle America (23 Ma, 10°) and Ecuador (32 Ma, 6°) do not.

### 3.5 Bendick & Bilham 2001

"How perfect is the Himalayan arc?", Geology 29(9):791 [S-abs, University of Montana record]:
- "a small circle of radius 1696 ± 55 km, centered at long 91.6° ± 1.6°E and lat 42.4° ± 2.1°N, for the extent of the arc
  between long 77.2° and 92.1°E".
- The pole is consistent whether seismicity, topography or stress state defines the boundary.
- No mechanism is proposed.

That is 15.3° [A], the median of Jarrard's oceanic arcs. Later papers quote 1 623 km, e.g. Vernant et al. 2014 and Bilham
2017 [2, search snippets].

### 3.6 Other published laws found

- **Schellart 2010**, JGR 115:B11406, doi:10.1029/2009JB006643 [S-abs, Crossref]. Laboratory models, η_SP/η_UM 66–1375:
  - "the radius of trench curvature (R_TC) progressively decreases with continuous trench retreat … but starts to increase
    when trench retreat changes to trench advance";
  - "R_TC increases with increasing η_SP/η_UM (i.e., progressively stronger slabs are progressively less curved) following a
    cubic root function";
  - Scotia (w ≈ 800 km) gives an effective η_SP/η_UM of ~1–2 × 10²;
  - the elastic sphere-indentation (Frank) model "should be rejected".
  - **This is the only closed-form-shaped law found: R_TC ∝ (η_SP/η_UM)^(1/3)**, at fixed scaled width 750 km and
    time-dependent. The coefficient is not in the abstract; the full text was blocked.
- **Schellart 2008**, G3 9:Q03014, doi:10.1029/2007GC001656 [S-abs, Crossref]. Trench shape by the slab's bending radius over
  the mantle depth, r_B/T_M:
  - ≤ ~0.3 concave;
  - ~0.3–0.5 concave with folding;
  - ≈ 0.5 "minor trench curvature";
  - ≥ ~0.8 "rectilinear trench".
- **Yamaoka, Fukao & Kumazawa 1986**, Rev. Geophys. 24:27 [S-abs, Crossref]. Slab shapes are fitted "largely by a simple
  bending of a spherical shell without surface deformation", plus tearing along gaps in seismicity. This is geometry, with no
  radius law.
- **Frank 1968**: angular radius = dip/2 [2, in Jarrard and Mahadevan]. Refuted: Tovish & Schubert 1978 [S-abs], Jarrard 1986
  [S-full], Schellart 2010 [S-abs].
- **Not arc curvature.** Wu et al. 2008 (mean 390 km over 207 profiles) and Capitanio et al. 2009 are about the slab's bending
  radius in vertical section [2 search snippet; S-abs for Capitanio]. They must not be confused with the map-view arc radius.
- **Not read:** Strak & Schellart (no slab-width/curvature paper found); "How slab age and width combine…" (G3 2022, 3-D
  spherical); Xue et al. "Fluid mechanics of free subduction on a sphere" (arXiv 2107.05141, Part 1 axisymmetric).

**Answer to Q3.** No published law gives an arc's map RADIUS from quantities the first land holds (rate, age, width, dip).
What exists:
- (a) Mahadevan's law for the arc's LENGTH between syntaxes, λ ~ √(Rh) ≈ 400 km or ~500 km, and the 50 Ma arc-or-straight
  rule;
- (b) Schellart's width classes and the cube-root dependence on a viscosity ratio the game does not hold;
- (c) the measured radii (Jarrard Table 1, log-normal, a positive trend with V_c, r = 0.51).

A lawful G5 could take its segment length from (a), arc-or-straight from the age, and the radius as a MARKED scatter from (c)
[A, a proposal, not a source].

---

## Q4. Brune, Williams & Müller 2018: rift obliquity

Solid Earth 9:1187–1206, doi:10.5194/se-9-1187-2018 [S-abs, Crossref; S-full, the journal's PDF]. **Confirmed at source.**

**From the abstract:**
- "the global mean rift obliquity since 230 Ma amounts to 34° with a standard deviation of 24°, using the convention that the
  angle of obliquity is spanned by extension direction and rift trend normal."
- "more than ∼70 % of all rift segments exceeded an obliquity of 20°".

**From the full text:**
- §4: the reference model (late-breakup continent–ocean boundaries) gives 34° ± 24°, and "69 % of all rifts" exceed 20°. The
  statistic is "in terms of rift length", sampled every 50 km along the continent–ocean boundaries, every 1 Myr, conjugate
  margins averaged.
- Weighted by passive-margin AREA (length × rift-normal velocity): mean 29°, 67 % > 20°.
- Early-breakup boundaries: mean 32°, 70 %.
- Per system:
  - South Atlantic: mean 38°, bimodal (0–25° in the south, 45–65° on the equatorial segment), 68 % > 20°;
  - North Atlantic: 34°, > 70 %;
  - India–Australo-Antarctica: 32°, > 60 %.
- Fig. 8 caption: "All three models result in global mean rift obliquities of ∼30° and oblique rifting for more than ∼70 %."
- Restated in §5 [2, via Brune]: Woodcock 1986, 59 % of present boundaries more than 22° oblique; Philippon & Corti 2016,
  73 % of rifts and ridges more than 30° oblique.

**For the study's §6.4 [A].** The distribution is broad and often bimodal, not a narrow peak at 34°. Read it by length,
against 34° ± 24°, and note that area weighting gives 29°.

---

## Summary of marks changed against the study's §2

- Sandwell 1986: the 6.28 Myr, the 10 Myr and the 100 Myr numbers are confirmed [S-abs]. "10 Myr" is the observed maximum
  ratio. Full or half rate stays OPEN, and so does the scatter.
- Dick et al. 2003: moves from [2] to [S-abs]. The ~12 mm/yr and up to ~20 mm/yr thresholds are FULL rates. Transforms still
  exist at 12–20 (SWIR, Ren 2022 [S-full]).
- NEW: Naar & Hey 1989 [S-abs], no transforms above ~145 mm/yr full. Sandwell & Smith 2009 [S-abs], 50–80 km segments below
  60 mm/yr and 100–1000 km above.
- Tovish & Schubert 1978: moves from [2] to [S-abs]. Jarrard 1986's Table 1 [S-full] gives 37 measured arc radii, most of them
  Tovish & Schubert's.
- Schellart 2007: moves from [2] to [S-abs + S-full]. No fit of curvature against W, only shape classes. NEW: Schellart 2010
  [S-abs], R_TC ∝ (η ratio)^(1/3).
- Mahadevan 2010: moves to [S-full]. The formula is for the arc LENGTH, λ = √(Rh), or λ ~ (E_l h_l³ H_m/E_m)^(1/4) ≈ 500 km,
  plus the > 50 Ma arc / < 50 Ma straight rule. There is no radius formula. The study's "√(R·h) [M]" guess is in fact the
  paper's viscous-shell result.
- Bendick & Bilham 2001: moves to [S-abs], 1 696 ± 55 km.
- Brune 2018: moves from [2] to [S-abs + S-full], 34° ± 24°, ~70 % > 20°.
