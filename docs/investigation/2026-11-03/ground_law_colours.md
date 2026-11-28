# The ground materials' law colours — measured spectra folded to the window's three bands (the surface design §6.1)

The import tool scales every scan's mean colour to its substance's LAW COLOUR (`ground_materials.json`, `target_albedo`). §6.1:
rocks from measured reflectance spectra (USGS splib07) folded ONCE to the three bands; soils from the weathering degree; the
paint stays an albedo and the light carries the star's colour. This note folds a measured spectrum (or a stated set of them)
for each of the sixteen materials plus glacier ice. Documents only: nothing in the tree changes until the owner's word.

## 1. The fold

`ρ_c = ∫ρ(λ)·S(λ)·x̄_c(λ)dλ / ∫S(λ)·x̄_c(λ)dλ`, c ∈ {R, G, B}, over 360–830 nm on the 1 nm grid.

- **S = 1, CIE illuminant E (equal energy).** NOT D65, NOT sunlight: the star's colour is the light's (the colours design's one
  convention, B-24). With S = E a spectrally flat reflector of any level r folds to exactly (r, r, r).
- **x̄_c** = the CIE 1931 2° colour-matching functions (CIE 018:2019 data table `CIE_xyz_1931_2deg.csv`, 1 nm, DOI
  10.25039/CIE.DS.xvudnb9b) taken through the IEC 61966-2-1 XYZ→linear-Rec.709 matrix
  `M = [[3.2404542, −1.5371385, −0.4985314], [−0.9692660, 1.8760108, 0.0415560], [0.0556434, −0.2040259, 1.0572252]]`.
- **Normalisation.** Dividing each channel by its own white integral equals using the Rec.709-primaries matrix built for white
  point E: `M_E = diag(1/(M·W_E))·M`, with `W_E = (1.00008, 1, 1.00033)` (the table's integrals under E) and
  `M·W_E = (1.20488, 0.94824, 0.90920)`, so
  `M_E = [[2.6894441, −1.2757619, −0.4137606], [−1.0221770, 1.9784198, 0.0438245], [0.0612006, −0.2244024, 1.1628123]]`
  (each row sums to 1; a perfect reflector gives [1, 1, 1]). The rows have negative lobes (R −0.37, G −0.14, B −0.13 of their
  integral), so a strongly saturated spectrum can fold slightly below 0 in a channel; none of the chosen sets does.
- **Sampling.** Each spectrum is interpolated linearly onto the CIE grid; outside its measured range it is held flat. The
  channels' weight below 400 nm is under 0.6 % (B) and above 700 nm under 0.4 %, so the hold is negligible for every source here.
- **Sets.** Where a row averages several spectra, it averages the folded triples with equal weight per spectrum (per member kind
  where the material lumps kinds). Y is the fold's own luminance (`∫ρȳ/∫ȳ` under E). sRGB 8-bit is the IEC transfer of the
  linear triple, for reference only.
- **Geometry.** The sources are bidirectional or directional reflectance factors (lab and field) except the snow, which is a
  field hemispherical albedo; each is used as the albedo (the usual approximation).

## 2. The sources

- **USGS splib07a** — Kokaly, R.F. et al. 2017, *USGS Spectral Library Version 7*, USGS Data Series 1035, doi:10.3133/ds1035;
  data doi:10.5066/F7RR1WDJ. The official ScienceBase host refused the download behind a browser check; the `splib07a` ASCII
  files and their HTML sample descriptions were read from a public mirror of the release (GitHub `Skylar-TyZhang/EX-spec`,
  branch `shiny-app`, `ASCIIdata/ASCIIdata_splib07a/`); the record numbers in the headers are the release's. Instruments: BECK
  (Beckman, 0.2–3 µm), ASDFR (ASD, 0.35–2.5 µm). splib07 holds few whole rocks: two basalts, one limestone, one phyllite.
- **ECOSTRESS 1.0** (the ASTER library's successor) — Meerdink, S.K. et al. 2019, *Remote Sens. Environ.* 230:111196;
  Baldridge, A.M. et al. 2009, *Remote Sens. Environ.* 113:711–715; files from `speclib.jpl.nasa.gov/ecospeclibdata/`. Only
  `solid` (whole-rock) samples are used, never the `fine`/`coarse` powders; surfaces labelled "fresh", "cut" (sawn) or
  hydrothermally "altered" are excluded. Its snow, frost and ice spectra are MODELLED below 2.08 µm (their own headers) and are
  not used.
- **ICRAF-ISRIC Soil VNIR Spectral Library** — World Agroforestry Centre (ICRAF) & ISRIC 2010, doi:10.34725/DVN/MFHA9C:
  4 438 archived ISRIC profile samples, 350–2500 nm at 10 nm, measured at ICRAF's spectral laboratory on the dry archived
  samples (the exact preparation is in the library's report, not checked here — UNVERIFIED), with each profile's FAO-88
  classification and, for some horizons, the elemental oxides.
- **RELAB / LSCC** — Brown University RELAB, PDS4 bundle `urn:nasa:pds:relab` (PDS Geosciences Node); the Lunar Soil
  Characterization Consortium soils (Taylor, L.A. et al. 2001, *J. Geophys. Res.* 106(E11):27985), i = 30°, e = 0°; and the
  Apollo 16 62231 calibration standard (Pieters, C.M. 1999, the volume's `document/pieter99.pdf`; `mkls_0001/calib/relabbdr.tab`).
- **Snow** — Wuttke, S., Seckmeyer, G., König-Langlo, G. 2006, *Ann. Geophys.* 24:7–21; data doi:10.1594/PANGAEA.859364
  (daily-mean field albedo at Neumayer, Antarctica, 2–8 January 2004, at 305/320/350/400/499/550/695/800/1000 nm).
- **Glacier ice** — Hartl, L. et al. 2020, *The Cryosphere* 14:4063–4081; data doi:10.1594/PANGAEA.915932 (246 bare-ice
  reflectance spectra, Jamtalferner ablation zone, Austria, ASD FieldSpec 2, 325–1075 nm, 4 September 2019).

## 3. The law colours

| # | Material | Spectra (sample IDs) | Surface | Linear Rec.709 | sRGB 8-bit | Y |
|---|---|---|---|---|---|---|
| 1 | Basalt / gabbro | splib07a `Basalt_weathered BR93-43` (BECKb, rec. 11856) + `Pyroxene_Basalt CU01-20A` (ASDFRa, rec. 13145) | natural weathered surfaces (Newberry Mtns CA; Cuprite NV) | **[0.160, 0.141, 0.112]** | 111, 105, 94 | 0.144 |
| 2 | Granite / andesite / quartzite | ECOSTRESS: granitoids `granite_h1,h2,h3,h5`, `ward10,12,13,14`, `granodior_h1,h2`, `ward26`; andesites `andesite_h1,h2,h4`, `ward27,28,30`; quartzites `ap-958-111`, `ward93,94` — mean of the three kind means | whole-rock hand specimens / chips | **[0.225, 0.202, 0.178]** | 130, 124, 117 | 0.206 |
| 3 | Sandstone | ECOSTRESS `ward58`–`ward64` (Berea, Potsdam red, Portland brownstone, flagstone, arkose, argillaceous, glauconitic) | whole-rock hand specimens | **[0.257, 0.210, 0.165]** | 139, 126, 113 | 0.219 |
| 4 | Limestone / marble | splib07a `Limestone CU02-11A` (ASDFRa, rec. 12770), Cambrian Mule Spring Lst., Cuprite NV | the WEATHERED surface (its description) | **[0.213, 0.189, 0.152]** | 127, 120, 109 | 0.193 |
| 5 | Shale / slate | splib07a `Chlorite_Phyllite CU91-238A` (BECKb) + ECOSTRESS shales `ward51,53,54,55`, slates `ward91,92`, phyllite `ward85` | whole-rock | **[0.133, 0.115, 0.104]** | 102, 95, 91 | 0.119 |
| 6 | Weathered rock face | the equal mean of rows 1–5 | as rows 1–5 | **[0.198, 0.171, 0.142]** | 123, 115, 105 | 0.176 |
| 7 | Soil — young, stony | ICRAF-ISRIC topsoils, FAO Leptosols + Regosols (n = 15) | air-dry fine earth | **[0.218, 0.153, 0.095]** | 128, 109, 87 | 0.166 |
| 8 | Soil — moderate | ICRAF-ISRIC topsoils, Cambisols (n = 68) | air-dry fine earth | **[0.225, 0.138, 0.075]** | 130, 104, 77 | 0.156 |
| 9 | Soil — developed | ICRAF-ISRIC topsoils, Luvisols, Lixisols, Acrisols, Alisols (n = 100) | air-dry fine earth | **[0.237, 0.147, 0.080]** | 134, 107, 80 | 0.166 |
| 10 | Soil — strongly weathered (red) | ICRAF-ISRIC topsoils, Ferralsols, Nitisols, Plinthosols (n = 57) | air-dry fine earth | **[0.167, 0.094, 0.052]** | 114, 86, 64 | 0.110 |
| 11 | Gravel / scree | NO measured scree spectrum found — row 6 taken (scree is the face's own debris; INFERRED, UNVERIFIED) | — | **[0.198, 0.171, 0.142]** | 123, 115, 105 | 0.176 |
| 12 | Alluvium / mud | ICRAF-ISRIC topsoils, Fluvisols (soils on recent alluvium, n = 11) | air-dry fine earth | **[0.249, 0.185, 0.118]** | 137, 119, 96 | 0.197 |
| 13 | Sand | splib07a `Sand GrndIsle1` (clean dune sand), `Sand GrndIsle2` (dry beach), `Sand DWO-3-DEL2ar1` (bare sand), Louisiana, 2010 field spectra | natural field surfaces | **[0.235, 0.198, 0.137]** | 133, 123, 103 | 0.203 |
| 14 | Salt crust | splib07a `Halite HS433.1B`–`.4B` (ASDFRa; one Kansas halite at four grain sizes) | lab, pure halite | **[0.827, 0.785, 0.709]** | 235, 229, 219 | 0.791 |
| 15 | Snow | Wuttke et al. 2006, Neumayer, mean of the six daily spectra | field hemispherical albedo | **[0.949, 0.979, 0.981]** | 249, 253, 253 | 0.971 |
| 16 | Regolith (lunar) | RELAB LSCC < 45 µm, mature/submature: highlands 62231,21 (`c1lr97`), 64801,155 (`c1lr101`), 61141,75 (`c1lr109`); maria 10084,1960 (`c1lr68`), 79221,118 (`c2lr39`), 70181,147 (`c2lr45`); area mean with the maria at 16 % | returned soils, i 30° e 0° | **[0.154, 0.135, 0.109]** | 109, 103, 93 | 0.138 |
| 17 | Glacier ice (later) | Hartl et al. 2020, Jamtalferner: the brightest quartile of the 246 spectra (n = 62, Y ≥ 0.349) | field, bare ablation ice | **[0.430, 0.452, 0.441]** | 175, 179, 177 | 0.446 |

## 4. Uncertainty, per material (spread among comparable samples)

1. **Basalt / gabbro.** The two splib07 weathered surfaces: Y 0.130 and 0.159. splib07's FRESH interior of the same flow
   (`BR93-46B`) folds to [0.107, 0.090, 0.075], Y 0.094 — weathering lightens it a half. ECOSTRESS whole-rock basalts, gabbros,
   diabases, norites (n = 48): mean [0.124, 0.115, 0.111], Y 0.043–0.291 (mean 0.117); its Jordan chips (Perkin-Elmer) rise
   below 450 nm, an instrument edge not ruled out, and fold bluish. ECOSTRESS's two labelled weathered basalt surfaces (`me3`,
   `me5`) give Y 0.16–0.18, agreeing with the choice. Desert varnish on any rock (splib07, three) folds to Y 0.06.
2. **Granite / andesite / quartzite.** No splib07 whole rock. Granitoids (n = 11) [0.235, 0.219, 0.193], Y 0.108–0.357;
   andesites (n = 6) [0.168, 0.167, 0.145], Y 0.067–0.224; quartzites (n = 3) [0.270, 0.221, 0.197], Y 0.136–0.297. Surfaces are
   hand specimens whose state the library does not give; weathered faces are likely darker (cf. row 1).
3. **Sandstone.** n = 7, Y 0.111 (brownstone) to 0.426 (grey Berea); hue from grey to red (Potsdam [0.338, 0.188, 0.136]).
   The widest hue spread of the rocks — a sandstone's iron coating, not its kind, sets the colour.
4. **Limestone / marble — the largest disagreement.** One weathered surface (splib07) against ECOSTRESS whole-rock limestones,
   dolostones and marbles (n = 25): mean [0.401, 0.373, 0.330], Y 0.089–0.743 (mean 0.377), twice as bright. The splib07 sample
   is a dark limestone; the ECOSTRESS chips' surfaces are mostly fresh. Taken as ruled (splib07 first, the weathered surface
   preferred); the owner may prefer the pooled mean — the window decides.
5. **Shale / slate.** n = 8, Y 0.069–0.184; red slate (`ward91`) [0.249, 0.163, 0.148] is the outlier. The ECOSTRESS
   "phosphorite" chips filed under shale are ore and left out.
6. **Weathered rock face.** A mean of means, not one spectrum. Check: splib07's three weathered surfaces (two basalts, one
   limestone) fold to [0.178, 0.157, 0.125], Y 0.160. A lithology-weighted mean (by the exposed share of each rock on land) would
   be the lawful refinement; the weights are not sourced here.
7–10. **Soils.** Topsoils only (horizon top at 0 cm), FAO-88 major group of the profile mapped to a weathering stage: young
   (Leptosol, Regosol) → moderate (Cambisol) → developed (Luvisol, Lixisol, Acrisol, Alisol) → strongly weathered (Ferralsol,
   Nitisol, Plinthosol) — the WRB order of increasing weathering (Driessen, P. et al. 2001, *Lecture notes on the major soils of
   the world*, FAO World Soil Resources Report 94). The mapping from the West, Galy & Bickle 2005 degree `W/(χ·e)` to these four
   stages is INFERRED (UNVERIFIED): the library's own chemistry checks it only thinly — 21 topsoils whose profile has oxides,
   binned by the chemical index of alteration (Nesbitt & Young 1982) as `d = (CIA − 50)/50`: the CIA ≥ 90 bin (n = 4) folds to
   [0.161, 0.089, 0.048], matching stage 4. Measured trend: redder with the degree (R/G 1.42 → 1.63 → 1.61 → 1.78), the last
   stage darker (organic, iron-oxide-coated fine earth). Spread (Y, inter-quartile): 0.113–0.227, 0.113–0.211, 0.119–0.206,
   0.071–0.140; per group within a stage: Leptosols 0.096 vs Regosols 0.183; Lixisols 0.132 vs Alisols 0.210. The lab soils are
   dry and sieved: a field-moist surface is darker, and a "stony" surface carries rock fragments the sieve removed (between row 7
   and row 6). The strongly weathered SUBSOIL (horizon top 20–100 cm, n = 177) is the red one, [0.255, 0.131, 0.062] — what a cut
   or eroded surface shows, not the topsoil. Older ECOSTRESS (JHU) soils were not used: several fold to negative blue (their
   visible end is unreliable) and the set has one Ultisol and no Oxisol.
11. **Gravel / scree.** No library holds a measured scree or gravel spectrum. Row 6 is an inference; the arid end is a varnished
   desert pavement (splib07 `Desert_Varnish GDS78A`, Y 0.056).
12. **Alluvium / mud.** Fluvisols, n = 11, Y inter-quartile 0.162–0.230. A dry playa floor is far brighter: splib07 Stonewall
   Playa field averages (174 spectra), [0.478, 0.344, 0.210], Y 0.37. Wet mud is darker than either; wetness is not in the fold.
13. **Sand.** The three Y 0.144–0.245. Sands span the widest range of any material: white gypsum dune sand (ECOSTRESS
   `0015`) Y 0.716; brown quartz psamments Y 0.13–0.15. The value is a Gulf-coast quartz beach.
14. **Salt crust.** Pure halite of four grain sizes, Y 0.699–0.841 — the upper bound. Natural crusts hold clay: ECOSTRESS
   salt-affected playa soils (`89p1763`, `89p1805`) [0.455, 0.328, 0.166], Y 0.31–0.39. No splib07 field crust exists.
15. **Snow.** The Neumayer albedo is measured at only four visible wavelengths (400, 499, 550, 695 nm, mean 0.975/0.984/0.978/
   0.928); the fold interpolates linearly between them, so R carries the most error (a few thousandths). One day exceeds 1.0 at
   499–550 nm (the authors' cosine error on a clear day), kept in the mean. A lab bidirectional reflectance of fresh Colorado snow
   (splib07 `Melting_snow mSnw01a`, before melting) folds to [0.827, 0.833, 0.833], Y 0.831 — a reflectance factor in a lab
   geometry, lower than the field albedo; impurities, grain growth and melt bring real snow between the two.
16. **Regolith.** Highlands [0.170, 0.149, 0.120] (Y 0.148–0.155); maria [0.068, 0.060, 0.050] (Y 0.058–0.065); the 62231
   Clementine standard [0.159, 0.141, 0.114]. Immature soils are much brighter (61221: Y 0.354). The 16 % mare share is the
   commonly quoted figure, not sourced here (UNVERIFIED); the < 45 µm fraction is slightly brighter than bulk soil. For another
   airless body the crust's own law should choose between the two ends rather than this Moon mean.
17. **Glacier ice.** All 246: Y 0.026–0.679, mean 0.232 (an impurity-rich Alpine ablation zone in September 2019). The value
   is the clean-ice quartile (its Y floor 0.349 coincides with the lower bound of "clean ice", 0.34–0.51, in Cuffey & Paterson
   2010, *The Physics of Glaciers*, 4th ed., the surface-albedo table); the middle half folds to [0.193, 0.203, 0.189], the darkest quartile to
   [0.080, 0.081, 0.067]. Dirt on ice is its own law, not this colour. The ECOSTRESS "ice" (Y 0.018) is a model of a specular
   slab, not a measurement.

## 5. Today's three interim targets against the law

| Material | Interim (`ground_materials.json`) | Law | Change |
|---|---|---|---|
| Weathered rock face | [0.30, 0.29, 0.27] (sRGB 149, 147, 142) | [0.198, 0.171, 0.142] (123, 115, 105) | ~40 % darker (Y 0.29 → 0.18) and warmer (R/B 1.11 → 1.39) |
| Soil (one paint) | [0.17, 0.12, 0.08] (115, 97, 80) | moderate [0.225, 0.138, 0.075] (130, 104, 77); strongly weathered [0.167, 0.094, 0.052] | the moderate soil ~20 % lighter and more saturated (B/R 0.47 → 0.33); the interim sits between stages 2 and 4 |
| Snow | [0.85, 0.87, 0.90] (237, 240, 243) | [0.949, 0.979, 0.981] (249, 253, 253) | ~12 % brighter, nearly neutral (B − R 0.05 → 0.03); the interim matches the lab snow's level, not the field albedo |

## 6. What could not be sourced

- **Gravel / scree**: no measured spectrum; row 11 is inferred from row 6.
- **A natural salt crust**: only pure halite (lab) and salt-affected playa soils; the crust's value is an upper bound.
- **Glacier ice**: one glacier, one day; no measured clean-ice albedo spectrum from a second site was folded.
- **Soil weathering degree → stage**: the stage order is published (WRB), the numeric boundaries on `W/(χ·e)` are not; the
  chemical check has 21 topsoils.
- **Weathered surfaces of granite, sandstone, shale**: neither library labels any; rows 2, 3, 5 are whole-rock specimens of
  unstated surface.
- **The official splib07 host** refused an automated download; the files came from a public mirror (§2).

## 7. The forest floor's litters (ruling B232, 2026-11-11)

The owner: *"Measured litter colour, own kind"* — the broad-leaf litter and the needle litter are their own ground kinds
(`vd_client::ground_lattice::LITTER_BROADLEAF_KIND`, `LITTER_NEEDLE_KIND`), each at a measured colour folded by §1 (the fold
checked here against row 13's three sands: [0.235, 0.198, 0.137], to the thousandth).

| Kind | Spectra (sample IDs) | Surface | Linear Rec.709 | sRGB 8-bit | Y |
|---|---|---|---|---|---|
| Broad-leaf litter | ECOSTRESS 1.0 (UCSB, ASD, bidirectional): `Misc Leaf Litter` LL-1-87y, LL-2-89z (Harvard Forest, Massachusetts, 2013) + `Quercus sp. litter` VH318, VH319, VH320 (Sierra Nevada, 37.044 N 119.302 W, 2014); each spectrum alike | fallen leaves, lab | **[0.291, 0.211, 0.124]** | 147, 127, 99 | 0.226 |
| Needle litter (MARKED) | ECOSTRESS 1.0 (UCSB, ASD) `dry needles`: *Abies concolor* VH325–VH327, *Pinus lambertiana* VH328–VH330, *P. ponderosa* VH322–VH324 (all Sierra Nevada, 2014), *P. coulteri* VH339–VH341 (Santa Barbara, 2015; "taken from dead trees"); each spectrum alike (three a species) | dead dry needles, lab | **[0.225, 0.136, 0.076]** | 131, 103, 78 | 0.155 |

- **splib07a holds no litter.** Its `Oak Oak-Leaf-2 dried` (rec. 21778) and `Willow Willow-Leaves-1 dry` are GREEN leaves
  oven-dried (the oak "a dull green", folding [0.159, 0.179, 0.082]); `Aspen Aspen-4 yellow-top` is a senescent leaf cut from
  the tree ([0.496, 0.330, 0.010]); `Willow_Dead FluvTailSite_A` a dead standing willow ([0.194, 0.117, 0.059]); every needle
  in splib07a is fresh. So both rows come from ECOSTRESS (§2), the law colours' second library.
- **The needles are MARKED**: the four species' records say "dry needles" in the non-photosynthetic class, collected with the
  `Quercus sp. litter` at the same place and date, but none says the needles lay on the floor (*P. coulteri*'s were taken from
  dead trees). They are the nearest measured needle litter found.
- **Spread.** Broad-leaf: Harvard [0.225, 0.158, 0.095] (Y 0.147–0.194) against the oak litter [0.335, 0.247, 0.143] (Y 0.204–
  0.293); the oak's brighter, the temperate forest's mixed litter darker. Needles by species: Abies [0.202, 0.135, 0.079],
  *P. lambertiana* [0.251, 0.136, 0.074], *P. ponderosa* [0.262, 0.153, 0.080], *P. coulteri* [0.187, 0.120, 0.068]
  (Y 0.106–0.208). For comparison, ECOSTRESS's grass litter VH356–VH359 folds to [0.225, 0.157, 0.090].
- **What the colour is not.** A damp floor is darker (the wet law's darkening is the wet ground's, not folded here); the litter's
  decay stage moves it toward the humus's; the season's fresh fall (Aspen's yellow) is the season look's (the study's Q9).
- **Files.** splib07a's from the public mirror (§2; the official ScienceBase host still refuses an automated download), ECOSTRESS
  from `speclib.jpl.nasa.gov/ecospeclibdata/`, the CIE table from `files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv`
  (MD5 17cca777db64b17170f06f67ce9d3ab7) — read as data, outside the repo.

## B302 — the measured leaves (2026-11-28)
The broad-leaved forest's and the conifers' living cover (`vd_client::substance::PLANT_LAW_COLOUR`, the manifest's
`plant_broadleaf` and `plant_conifer` targets, the trees' leaf textures `leaf_law4.py`) move from splib07a's fresh leaves and
needles to better-measured leaves, by the same fold (§1; `leaf_fold.py` in the session's scratch, copied to the archive):

| Life form | Source | Linear Rec.709 R | T/R by band | R/G |
|---|---|---|---|---|
| broad-leaved forest | PROSPECT-5 (Jacquemoud & Baret 1990; Feret et al. 2008, RSE 112:3030, its coefficients and α 40°) at the ANGERS dataset's mean (Table 1: Cab 33.4 µg/cm², Car 8.7, Cw 0.0116 cm, Cm 0.0052 g/cm²; N 1.5, the table states none — R/G 0.678–0.694 over N 1.3–1.8) | 0.0752, 0.1101, 0.0371 | 1.10, 1.09, 0 (the blue fold negative under the signed matching functions) | 0.683 |
| conifers | 344 measured Norway spruce needle spectra (Hovi et al. 2022; Lukeš & Homolová's data, CC BY 4.0), each folded, the folds averaged | 0.0956, 0.1347, 0.0582 | 0.32, 0.35, 0.086 | 0.710 |

The splib07a means they replace: (0.073, 0.094, 0.051), R/G 0.78 (an oak's and two aspens' fresh leaves) and (0.107, 0.123, 0.070),
R/G 0.87 (blue and Engelmann spruce, lodgepole and piñon pine — blue spruce's glaucous wax among them). The model was checked line
by line against the `prosail` package's published source and its coefficient table is the package's own (not run, not shipped).

