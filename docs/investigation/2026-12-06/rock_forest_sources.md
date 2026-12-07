# The rock forest by law: how much forest bare and thin-soiled rock holds — sources (2026-12-06)

Read-only study for ruling B361 ("Research first"). No code was changed, built or run. Read against `crates/terrain/src/soil.rs`
(the steady soil law), `crates/terrain/src/substance.rs` (the node's exposure `E/P₀`, `BUCKET_WATER_PER_M`),
`crates/terrain/src/substance/ecotone.rs` (`root_zone_mm`, `deep_share`, `tree_share`), `crates/client/src/ecotone.rs`
(`root_zone`, `walter_bucket`, `bare_cell`), `crates/terrain/src/fine/rock.rs` (the rock families), and the earlier studies, which
are cited and not repeated: `docs/investigation/2026-11-26/canopy_cover_sources.md` (the canopy law, §2.6 the root zone),
`docs/investigation/2026-11-26/two_layer_sources.md` (Walter's cascade), `docs/investigation/2026-11-30/rock_sources.md` and
`rocks_by_law_design.md` (fracture spacing, Neely 2019), `docs/investigation/2026-11-06/cliff_law_sources.md`.

**Marks.** [S] read at source here (the paper's own text: the publisher's PDF, the author's accepted manuscript, or a thesis
chapter). [2] second-hand (an abstract, an index record, a review or a later paper quoting it — to be read before anything is
built). [M] our modelling: an inference, a composition of laws, or arithmetic done here.

**Finding in one paragraph.** (1) On Earth the trees' water on thin-soiled and bare upland rock lives mostly BELOW the soil, in
the weathered and fractured bedrock ("rock moisture"): 280 ± 140 mm at Rivendell under 30–75 cm of soil, 4.7 times the soil's
(Rempe & Dietrich 2018), ~1 400 mm in the Southern Sierra's 15 m regolith (Klos et al. 2018); the climate-sized root zone exceeds
a 2 m soil on 37 % of the vegetated land (Stocker et al. 2023) and woody plants routinely draw bedrock water across the US
(McCormick et al. 2021). So the soil law's "bare" — no MOBILE regolith — is not the trees' verdict. (2) But rock is not
always a reservoir: where the weathered zone is thin or the rock fresh and unfractured, the same climate carries savanna or
bare rock — 89 % against 21 % canopy on two Franciscan rocks under ~1 900 mm of rain (Hahm et al. 2019), 64–68 % against 6 % on
neighbouring Sierra plutons (Hahm et al. 2014), canopy ×5 from 1.5 m to 7.7 m of soil-plus-saprolite (Callahan et al. 2022);
fresh granite's matrix holds ≤ 1 % porosity and roots live only in its joints (Graham, Rossi & Hubbert 2010). (3) The published
form that unites both is STORAGE AGAINST DEFICIT: the trees need the root zone the climate's dry-season deficit sets (the game's
`root_zone_mm`, Wang-Erlandsson 2016), and they get the smaller of that and what the ground can store (soil + rock moisture);
forest where storage ≥ deficit, savanna/open where it falls short (Hahm 2019; McCormick 2021's `S_bedrock = S_r − S_soil`). In
the game this is ONE change in an existing call: the trees' deep layer `w2` becomes `min(S_R − w1, S_sub)` in place of
`S_R − w1`. (4) The missing input is the weathered zone's thickness `H_w`: the one physical law for it (Rempe & Dietrich 2014,
fresh-bedrock drainage) needs the fresh rock's `K/φ`, which spans five orders of magnitude and has Earth calibrations for two
sedimentary rocks only; glaciation strips the zone (Klos 2018) and the game does not yet hold where the ice cut. (5) No source
gives a slope at which trees stop: trees stand on vertical cliffs where joints hold water (Larson's cliff forests); on threshold
slopes the outcrop share rises gradually with erosion while the forest persists, thinner (DiBiase 2012; Milodowski 2016).

---

## 1. The question and what the game has

**The ruling.** B361: the far-view work waits for "a law of how much forest bare and thin-soiled rock holds (the trees' water in
weathered bedrock and its fractures), researched at source and benched with renders before any build; today's trees stay on the
rock meanwhile."

**What the game computes today** [S code]:
- **The soil law** (`terrain::soil`, Oregon Coast Range constants): steady depth `h = h₀·max(s, 0)` from the soil potential
  `s = ln((ρr/ρs)·P₀/D)`, `D` the nonlinear creep's divergence (Roering, Kirchner & Dietrich 1999); bare rock where `s ≤ 0` or
  `S ≥ S_c = 1.25`. The node's exposure (`substance::node`) is bare province rock where `E/P₀ ≥ 2` (DiBiase, Heimsath & Whipple
  2012), with `P₀ = 77 m/Myr` (Tennessee Valley) — while the fine soil law uses `P₀ = 268 m/Myr` (Oregon): two production rates
  in the two laws (a reading for §5, not this study's question). At the glacier stand every node reads exposure 1.00 and the
  placed bare rock 0.975–1.0.
- **The canopy law** (`ecotone::tree_share`, `deep_share`, client `walter_bucket`): Cai's green share split by Walter's two
  layers — the grasses' topsoil `w1` = the cell's soil to Jackson's 0.61 m at `BUCKET_WATER_PER_M` = 0.15 m/m; the trees' deep
  layer `w2 = max(0, S_R − w1)`, where `S_R` is `root_zone_mm` (the climate's dry-season deficit at the kinds' Gumbel return
  periods, Wang-Erlandsson et al. 2016). On a bare cell `w1 → 0` and `w2 = S_R`: the trees get the whole climate-sized root
  zone whatever the ground holds — the "infinitely deep weathered rock" end member. The soil-only try (`far_s_oct25`) was the
  other end member, "no rock storage".

So the two laws do not disagree about the same quantity: the soil law speaks of the MOBILE regolith; the canopy law of the
trees' water, which on Earth sits mostly in IMMOBILE weathered rock that the soil law does not represent (Rempe & Dietrich 2018:
"There is no relationship, however, between soil thickness and the thickness of weathered bedrock hosting rock moisture").

---

## 2. The laws and the measurements

### 2.1 Rempe & Dietrich 2018 — rock moisture measured [S, PNAS PDF]

- **Site.** Rivendell hillslope, Elder Creek, Angelo Reserve, Northern California Coast Ranges (39°43′44″N, 123°38′39″W); MAP
  ~2 042 mm, Mediterranean (rain out of phase with demand); Coastal Belt Franciscan argillite with minor greywacke; steep,
  dense evergreen forest (Douglas fir, tanoak, madrone, live oak).
- **Structure.** Weathering profile "thickens upslope from 4 m near the channel to 25 m at the divide"; "Thin (30–75 cm thick)
  soils overlie up to 4 m of saprolite … and up to 20 m of weathered bedrock". Roots observed to 16 m in drill samples.
- **Storage.** Rock moisture `S` = depth-integrated change of volumetric water content between the soil's base and the water
  table. Each well fills to a characteristic `S_max` every wet season, then "rapidly passes any additional rainfall downward to
  groundwater": `S_max` 100–550 mm by well (550 and 350 mm at the ridge, 170–330 mm midslope, 100 mm near the channel); mean
  **280 ± 140 mm = 4.7 × the soil's S_max**. In mid-June 50–403 mm of rock moisture remained against < 25 mm of soil moisture;
  dry-season decline after mid-June 164–194 mm, mean dry-season decline 280 mm; the depleted reservoir "hosted within a 4- to
  12-m-thick zone". Transpired rock moisture: up to 13 % of a mean year's rain, 27 % in the drought year 2014 (1 027 mm), and the
  reservoir refilled to the same `S_max` even then.
- **Use.** A measured reservoir shape, not a predictive law: `S_max` scales with the weathered zone's thickness along the
  hillslope (thickest under the ridge — exactly where the soil potential reads bare, convex). Calibration body: Rivendell.

### 2.2 Hahm et al. 2019 — the weathered zone's thickness decides forest against savanna [S, WRR PDF]

- **Design.** Two Franciscan belts, same climate: Coastal Belt (Elder Creek; MAP 2 042 mm, MAT 12.4 °C) and Central Belt
  mélange (Dry Creek; MAP 1 811 mm, MAT 13.3 °C); May–September PET ~704 / 725 mm.
- **Coastal Belt** (argillite + sandstone turbidites): weathered ~30 m at the ridge; seasonal storage soil 60 ± 17 mm + rock
  280 ± 140 mm; **canopy 89 % mean (93 ± 12 % median)**; mean hillslope gradient **50.4 %** (~27°); erosion 0.2 mm/yr
  (Holocene), 0.4 mm/yr (Pleistocene). Mixed broadleaf–needleleaf evergreen forest.
- **Central Belt** (argillite-matrix mélange): fresh, saturated mélange 2–4 m below the surface, "total dynamic water storage
  capacity (100–200 mm)"; the subsurface saturates after 100–200 mm of rain (dynamic porosity ~5 %) and sheds the rest as
  saturation overland flow; **canopy 21 % mean (11 ± 19 % median)**; gradient 27.9 %; erosion 0.12 ± 0.01 mm/yr. Deciduous oak
  savanna with annual grass — "despite >1,800 mm of average precipitation". Sandstone blocks inside the mélange carry evergreen
  forest "islands". Aspect second: north-facing 25.9 vs south-facing 12.6 % canopy (Central), 92.9 vs 81.3 % (Coastal).
- **Law statement.** "subsurface dynamic water storage capacity scales with the depth of weathering"; the Coastal Belt "stores
  approximately 4 times more water seasonally"; the ecosystem difference "would not have been apparent from a study of the
  soils alone". Mechanism of the thin zone: the mélange's fresh rock is so impermeable that head gradients cannot drain it
  (Rempe & Dietrich 2014's bottom-up control, §2.10); a second factor is winter saturation (anoxia, a seedling bottleneck).
- **Note for the game.** The FORESTED belt is the steeper and faster-eroding one — steepness and erosion up to ~0.4 mm/yr do not
  remove forest where the weathered zone is thick. Calibration body: the Eel River CZO.

### 2.3 McCormick et al. 2021 — bedrock water use, the deficit decomposition [S, Nature PDF incl. Methods]

- **Method** (after Dralle et al. 2018 [2], Wang-Erlandsson 2016): `A(t_n→t_{n+1}) = ∫(F_out − F_in) dt` with `F_out = ET`,
  `F_in = P` (0 while areal snow cover ≥ `C₀` = 10 %); `D(t_{n+1}) = max(0, D(t_n) + A)`; `S_r` = the largest `D` over
  2003–2017 (a lower bound). **`S_bedrock = S_r − S_soil`**, `S_soil` the gNATSGO available water storage (field capacity to
  −15 bar, the highest estimate) where all soils in the 500 m pixel lie on bedrock within 1.5 m and woody cover ≥ 75 %.
- **Results.** "Over 45% of the wooded land area across the CONUS is underlain by shallow (<1.5 m deep) bedrock". Annual bedrock
  water deficits exceed 300 mm in places (> ¼ of MAP); in any year bedrock supplies transpiration on 28–30 % of California's and
  5–10 % of Texas's land area; bedrock "often constitutes the majority of total storage capacity in the root zone"; the largest
  `S_bedrock` in arid, semiarid and Mediterranean climates, evergreen forests, savannas and shrublands. Doubling `S_soil` shrinks
  the area of positive `S_bedrock` by only 35 %. Deficit methods approach the true capacity where rain and energy are out of
  phase and underestimate it where they are in phase.
- **Use.** The decomposition `S_r = S_soil + S_rock` is the game's own two-layer split: the soil layer the soil law gives, the
  rock layer what this study must supply. Calibration body: CONUS.

### 2.4 Stocker et al. 2023 — the rooting zone's storage, globally [S, accepted manuscript via Europe PMC]

- **Method.** CWD = running sum of `ET − P_in` (ALEXI thermal-infrared ET; WATCH-WFDEI rain; snow melting above 1 °C at
  1 mm d⁻¹ °C⁻¹), reset by rain; `S₀` diagnosed from the CWD at which EF or SIF ceases; `S_CWDX80` the 80-year Gumbel extreme of
  the annual CWD maxima — agrees with `S₀` (R² 0.76–0.83). Converted to rooting depth by texture, matches 5 524 rooting
  observations (r = 0.68 for the 90 % quantiles; 0.91 for the 10 % quantiles once capped at the water table).
- **Results.** Storage beyond 1 m (2 m) soil on 55 % (37 %) of the vegetated land; "plants tend to size their roots no deeper,
  and S₀ no larger, than what is suggested by observed CWD extremes"; **"mountain regions … particularly high S₀, in spite of
  shallow soil and regolith depths"**; the lowest S₀ where deficits are small (humid tropics, high latitudes) and in deserts; the
  best return period rises with forest cover.
- **Use.** Confirms the game's `S_R` as the climate's NEED and that Earth's ecosystems usually FIND it, mountains included. It
  makes no assumption about physical limits, so it cannot tell where the rock refuses. Calibration body: the globe at 0.05°.

### 2.5 Klos et al. 2018 — plant-accessible water in the Southern Sierra's regolith [S, WIREs Water PDF]

- Southern Sierra CZO, granite: soil + saprock + weathered bedrock 2–35 m; at the 1 100 m site total porosity ≥ 162 cm; available
  water capacity "approximately 0.20 cm³ cm⁻³ in the upper regolith (0–5 m depth)" and "0.05 cm³ cm⁻³ or less" below,
  "approximately 150 cm for a regolith thickness of 15 m"; the 2011–2015 drought's net depletion (ET − P) ~140 cm — "roots may
  extend to the base of the weathered rock profile approaching depths of 15–20 m"; mean dry-season drawdown ~46 cm/yr.
- Regolith thickness and storage rise with elevation 400 → 2 000 m, and are expected to FALL above ~2 300 m, "the lower limits
  of Pleistocene ice cover … due to the effects of glaciation". (A hypothesis stated with flux-tower support, not a survey.)
- **Use.** The crystalline family's storage per depth (two grades) and the glacial reset. Calibration body: Southern Sierra.

### 2.6 Weathered granite as a plant substrate — Graham, Rossi & Hubbert 2010 [S, GSA Today] and the field studies it cites

- "Fresh bedrock exposed at the land surface is an inhospitable substrate for most life" — "Water is not stored"; the rock mass
  between joints "contains minor porosity, usually 1% or less" (Twidale & Vidal Romaní 2005 [2]); vadose-zone joints ~50 cm
  apart; "Roots are confined to and fully occupy joint fractures to at least 4 m in depth".
- A Jeffrey pine site (Rose, Graham & Parker 2003 [2]; Hubbert et al. 2001 [2]): soil 75 cm at 20 % plant-available water = 15 cm;
  saprock 275 cm at **12 %** = 33 cm, "more than twice"; ET ≥ 40 cm/yr. Witty et al. 2003 [2]: weathered granite 0.12 cm/cm
  against soil 0.20; ponderosa seedlings reach saprock in 2 years. Jones & Graham 1993 [2]: weathered granite (San Bernardino and
  San Jacinto Mts) holds soil-like available water (−10 to −1 500 J/kg) over a zone several metres thick under soils < 0.3 m.
  Stone & Kalisz 1991 [2]: ponderosa roots 24 m into fractured rock, juniper > 61 m. Sternberg et al. 1996 [2]: chaparral roots
  > 4 m in saprock. Arkley 1981 [2]: Sierra mixed conifer draws its summer water from weathered rock below the soil.
  Zwieniecki & Newton 1996 [2]: conifers and ericaceous shrubs deplete soil–rock profiles to 3.2 m in SW Oregon's metamorphic
  rock. Schwinning 2010 [2]: the review "The ecohydrology of roots in rocks".
- **Use.** The plant-available water per depth of weathered crystalline rock (0.12 saprock; 0.20/0.05 by depth in §2.5) and the
  fresh rock's near-nought matrix storage. Calibration bodies: the Transverse Ranges and the Sierra Nevada.

### 2.7 Hahm, Riebe, Lukens & Araki 2014 — bedrock composition and canopy [S, PNAS PDF]

- Sierra Nevada batholith, mid-elevations (similar climate): tree-canopy cover **6 % to 81 %** by site, "changing abruptly at
  mapped contacts between plutons"; Bald Mountain Granite 6 ± 1 % (P₂O₅ 0.027 wt %) against Dinkey Creek Granodiorite 64 ± 1 %
  (0.197) and Bass Lake Tonalite 68 ± 2 % (0.140); ~45 % of Bald Mountain Granite bare against 10 % of a terrain-matched
  outlying area. Bulk geochemistry explains up to ~60 % of the variance; climate none.
- **Bare plutons erode > 2× slower** than soil-mantled ones (cosmogenic; slopes 6–33°): the bare rock is weathering-limited,
  not transport-limited. Candidate mechanisms named: weatherable minerals → porosity and storage, clay, phosphorus, and fracture
  density ("could promote vegetation by providing footholds for roots and reservoirs for water storage" — not measured).
- **Use.** A second kind of "bare": slow, P-poor, quartz-rich, sparsely jointed rock. The game's `E/P₀` exposure only knows the
  fast kind. Calibration body: Sierra Nevada batholith.

### 2.8 Callahan et al. 2022 — storage and demand from bedrock composition [S, accepted manuscript]

- Three plutons within 4.5 km, same climate and erosion rates (Callahan et al. 2019 [2]): from Bald Mountain to Duff Creek the
  canopy rises **fivefold** and ET threefold; mean porosity in the top 2 m 0.37 → 0.54 m³/m³; soil + saprolite **1.5 ± 0.1 m →
  7.7 ± 0.3 m**; unit pore volume rises with biotite and P. ET rises with pore volume (r² 0.51), each site on its own offset
  (nutrients add to storage). The denser stands died back more in 2011–2017 ("structural overshoot").
- **Use.** A third Sierra reading tying canopy to regolith storage (and a warning that storage alone does not set productivity).

### 2.9 Milodowski 2016 (thesis; Ecology 2015 chapter) — erosion rate, rock exposure and biomass [S, thesis ch. 3 and 5]

- Feather River, northern Sierra Nevada; erosion 20 → > 250 mm/kyr (Cascade Ridge to ~520 mm/kyr, regolith > 1 m → ~10 cm,
  Gabet et al. 2015 [2]). Mean basin slope (erosion proxy) explains 32 % of the variance in AGB, more than rain, temperature or
  lithology; across all 2nd-order catchments AGB falls with hilltop curvature (r² 0.05–0.10) and with rock exposure (r² 0.05).
- Rock exposure rises **linearly and gradually** with erosion (33–39 % of the variance): "rapidly eroding hillslopes frequently
  possessing a mosaic of bedrock outcrop and intermittent soil mantle" — still forested, at lower biomass. Lithology shifts the
  trend (the trondhjemite pluton barer; post-tectonic plutons less fractured → domes and "flaw-free bedrock walls").
- Mechanism proposed: less soil AND less saprolite at high erosion → less stored water; "Weathered granitic saprolite has an
  available water capacity of ~12%, which, whilst lower than that of soil (~20%), makes it a vital water store".
- **Use.** The steep, fast-eroding mountainside is a thinner forest on a rock–soil mosaic, not a bare slope.

### 2.10 Rempe & Dietrich 2014 — the weathered zone's thickness by fresh-bedrock drainage [S, PNAS PDF]

- **The law** (steady, soil-mantled hillslope of length `L` from divide `x = 0` to channel, incision = uplift = `C_o`):
  - surface (linear creep): `Z_s(x) = (ρr/ρs)·(C_o/2D)·(L² − x²)` (Eq. 1; a nonlinear-creep form in their SI);
  - fresh bedrock = the top of the slowly draining saturated rock, Boussinesq `(K/2)·∂²(Z_b²)/∂x² + φ·C_o = 0` (Eq. 2), so
    `Z_b(x) = √(φC_o/K)·√(L² − x²)` (Eq. 3);
  - **weathered thickness `H(x) = Z_s(x) − Z_b(x)`** (Eq. 4), thickest at the divide;
  - `Z_b0/Z_s0 = S_w/S_h`, `S_w = √(φC_o/K)` the water table's mean slope, `S_h` the hillslope's (Eq. 5); residence
    `T_r0 = H₀/C_o` (Eq. 6), 10⁵–10⁶ yr in their examples.
- **Calibrations** (back-calculated from observed `Z_b`): Rivendell argillite `K/φ ≈ 10⁻¹⁰ m/s` (`C_o` ≈ 0.4 mm/yr,
  `Z_b0/Z_s0` 0.72); Coos Bay greywacke `≈ 10⁻¹¹ m/s` (`C_o` ≈ 0.1 mm/yr, 0.83); Rondônia gneiss (`C_o` ≈ 0.004 mm/yr, 0.5; no
  `K/φ` stated). Fresh rock's `K` spans 10⁻¹²–10⁻² m/s and `φ` ~0–50 %; `Z_b` sits above the channel only for
  `K/φ` ~10⁻¹³–10⁻⁸ m/s (shales, unfractured metamorphic and igneous rock).
- **Domain stated by the authors**: if `S_w ≥ S_h` "bedrock is expected at the surface and the model no longer applies";
  "Steep slopes characterized by S_h above 1.0 are typically associated with exposed bedrock at the surface"; with nonlinear
  transport the weathered zone reaches a maximum and then THINS as `C_o` rises.
- **Check against Rivendell** [M]: `φC_o/K` = 1.27×10⁻¹¹/10⁻¹⁰ → `S_w` = 0.36; with the observed 0.72, `S_h` = 0.49 — Elder
  Creek's measured 50.4 % mean gradient (Hahm 2019, the catchment's); with `L` ≈ 200 m (Rempe 2018's section spans ~180 m),
  `H₀ = (0.49 − 0.36)·200` ≈ 27 m against the measured 25–30 m.
- **Sensitivity** [M]: a 500 m hillslope at `S_h` 0.7 (35°), `C_o` 0.5 mm/yr: `K/φ` 10⁻⁹ → `H₀` ≈ 290 m; 10⁻¹⁰ → ≈ 150 m;
  10⁻¹¹ → `S_w` 1.26 > `S_h`: fresh rock at the surface. One decade of an unmeasured rock property swings the answer from none to
  hundreds of metres, and the alpine threshold slope is at the edge of the stated domain.
- **On another body** [M]: `K = k·ρ_w·g/μ`, so the calibration carries as intrinsic `k/φ` (Rivendell ≈ 1.0×10⁻¹⁷ m² per unit
  porosity at 9.81 m/s², μ 10⁻³ Pa s) and the body's gravity enters `K`.

### 2.11 St. Clair et al. 2015 — topographic stress shapes the fractured zone [S, Science PDF]

- `s* = σ_t/(ρ·g·a)` (σ_t the horizontal tectonic compression across ridges and valleys, `a` the feature's horizontal length):
  `s* < ~1` — the fracture-rich zone parallels the surface; `s* > ~1` — it mirrors it (thick under ridges, thin under valleys),
  marked where `b/a > 0.05`. Gordon Gulch gneiss σ_t 1 MPa, s* 0.2; Calhoun granite gneiss 4.7 MPa, 1.2; Pond Branch schist
  8.4 MPa, 3.2. Seismic velocity and resistivity confirm the patterns.
- **Use.** The SHAPE of the fractured zone, not its depth; needs a regional tectonic stress the game does not state.

### 2.12 Riebe, Hahm & Brantley 2017 — four hypotheses for the deep critical zone [S, ESPL review]

- (1) topographic and tectonic stress (§2.11); (2) drainage of fresh bedrock (§2.10); (3) frost cracking — rock damage integrated
  over the time rock spends in the −3 to −8 °C window, deeper on poleward slopes (Anderson, Anderson & Tucker 2013 [2]);
  (4) erosion rate, fluid residence and mineral reactivity (reactive transport; Lebedeva & Brantley 2013 [2]: in the kinetic
  regime the steady regolith thickness is independent of erosion, in the local-equilibrium regime it thins with erosion and
  thickens with the pore fluid's Darcy velocity). Their synthesis: all four overprint; no single closed law yet.
- Bazilevskaya et al. 2013 [2 via Hahm 2019]: a ~10× deeper weathering front in granite than in diabase, from the granite's
  fracturing and connected porosity — the faster-weathering rock makes the thinner regolith.

### 2.13 Pelletier et al. 2016 — a global regolith thickness [S DAAC guide; paper 2]

- Upland "intact regolith" thickness = Fan et al. 2013's equilibrium water table depth ÷ 2, "following the Rempe and Dietrich
  (2014) model" (the ÷ 2 for unresolved low-order valleys); "an experimental product with a high degree of uncertainty". Fan et
  al. 2013 [2] is a 2-D groundwater solve on climate recharge and a permeability decaying with depth by slope.
- **Use.** The only global, any-terrain closure published; heavy (a groundwater solve) and uncertain.

### 2.14 Steep slopes, outcrops, cliffs, disturbance

- **DiBiase, Heimsath & Whipple 2012** [2]: San Gabriel Mts, mean slope and rock exposure both rise with erosion up to 1 mm/yr
  (the game's `E/P₀` law). **Heimsath et al. 2012** [2]: no sudden transition to bedrock landscapes; local soil production on
  steep, fast terrain "greatly exceed[s]" the low-relief maximum. **Larsen et al. 2014** [2]: Southern Alps, ~10 m/yr rain,
  ~35° slopes: soil production to 2.5 mm/yr, soil-mantled forest at erosion to ~10 mm/yr — the bare/soil verdict itself is
  climate-dependent.
- **Neely et al. 2019** [S, read in `rock_sources.md`]: 21–48 % bare rock over 35°, fracture density 5× apart between ranges.
- **Liu et al. 2019** [2, abstract only — the repositories refused the fetch]: Guizhou karst — "the cover of woody plants increases
  linearly with the number of cracks with a width of more than 1 mm, while the cover of herbaceous plants shows an opposite
  trend"; dolomite (few crevices, soil < 20 cm) herb-dominated, limestone (crevices) woody. The coefficients unread.
- **Larson, Matthes & Kelly** (Cliff Ecology, 2000 and papers) [2]: ancient, slow-growing *Thuja occidentalis* forests on the
  Niagara Escarpment's vertical cliff faces — the steepest ground holds trees where its joints hold water and roots.
- **Landslide turnover — Ohkubo et al. 2007** [S abstract]: Lambir Hills, Borneo: "TAD = LFR · RevT" (the share of canopy in
  scars = the formation rate × the revegetation time); LFR 0.029–0.058 %/yr, RevT 16.6 ± 13.2 yr → 0.5–1.0 % of the canopy
  [M]. As a law of erosion [M]: `LFR = E/h̄` (h̄ the mean scar depth) → `TAD = E·RevT/h̄`; at 1 mm/yr, 2 m, 17 yr → ~0.9 %; at
  the Southern Alps' 9 ± 4 mm/yr landslide denudation (Hovius et al. 1997 [2]) → ~8 %. Disturbance alone keeps steep forest
  nearly closed except in the fastest ranges.
- **Sandel & Svenning 2013** [2]: today's forests concentrate on slopes because people cleared the flats — no natural slope limit.
- **Fan et al. 2017** [2]: rooting depth follows infiltration depth on well-drained uplands and the water table in lowlands.

---

## 3. What each source gives the game

| Source | Gives | Inputs per 16 m cell | Held by the game? | Per place, deterministic? |
|---|---|---|---|---|
| Rempe & Dietrich 2018 [S] | rock moisture `S_max` 100–550 mm, ∝ weathered thickness | — (a measurement) | — | reading |
| Hahm 2019 [S] | storage 100–200 vs ~340 mm → canopy 21 vs 89 % | weathered thickness, rain timing | climate yes; thickness NO | reading + mechanism |
| McCormick 2021 [S] | `S_r = S_soil + S_bedrock` | deficit, soil storage | yes (`root_zone_mm`, soil law) | yes |
| Stocker 2023 [S] | the climate's need `S₀ ≈ S_CWDX80`; mountains high | deficit extremes | yes | yes |
| Klos 2018; Graham 2010 [S] | θ by depth/grade: 0.20 / 0.12 / 0.05; fresh ≤ 1 % porosity | grade, depth | NO (grade, depth) | yes, given them |
| Hahm 2014; Callahan 2022 [S] | lithology-limited canopy 6 % vs 64–68 %; ×5 with 1.5 → 7.7 m | composition (weatherability, P) | family only | reading |
| Milodowski 2016 [S] | exposure rises, biomass falls gradually with erosion | erosion, lithology | yes (solve's rates, family) | reading |
| Rempe & Dietrich 2014 [S] | `H(x) = Z_s − √(φC_o/K)·√(L² − x²)` | relief over the channel, divide distance, `C_o`, `K/φ` | relief, distances, `C_o` yes; `K/φ` NO | yes, closed form |
| St. Clair 2015 [S] | the fractured zone's shape by `s*` | σ_t, feature length | σ_t NO | yes |
| Pelletier 2016 [S guide] | regolith = water table depth ÷ 2 | a groundwater solve | NO | heavy |
| Liu 2019 [2] | woody cover linear in cracks > 1 mm | crack density | NO (joint spacing not held) | yes |
| Ohkubo 2007 [S abs] | scar share = rate × revegetation time | erosion, scar depth, RevT | erosion yes | yes |

---

## 4. Recommendation — the lawful combination

**A. Storage against deficit** [S law + M composition]. The trees' water is the smaller of what the climate makes them need and
what the ground can hold below the grasses' roots:

```
S_R   = root_zone_mm(P, PET, shares, return period)          (today: the climate's need, Wang-Erlandsson 2016; Stocker 2023)
w1    = θ_s · min(h_soil, z_grass)                            (today: the topsoil, Jackson's 0.61 m at 0.15 m/m)
S_sub = θ_s · max(0, h_soil − z_grass) + S_rock               (McCormick 2021's decomposition)
w2    = min(max(0, S_R − w1), S_sub)                          (THE CHANGE: today w2 = max(0, S_R − w1))
φ₂    = deep_share(rain, demand, frozen, (w1, w2));  trees = tree_share(G, (W, L), φ₂)   (unchanged)
```

Walter's cascade already passes the topsoil's excess to the deep layer, as rock moisture fills below soil and then sheds to
groundwater (Rempe 2018). Where `S_sub ≥ S_R − w1` nothing changes from today; where the rock holds less, `φ₂` and the canopy fall
CONTINUOUSLY (no threshold, no line — B233), down to the grasses' share on fresh rock. Run-on stays in the water term as today.

**B. The rock's storage** [S calibrations + M form]. `S_rock = Σ θ_w(grade) × thickness of that grade`, to the weathered zone's
base `H_w` (the roots reach it: Klos 2018's 15–20 m, Rempe's 16 m, Stone & Kalisz's 24 m):
- crystalline family (granite, gneiss): θ 0.20 in the upper 5 m of saprolite/saprock and 0.05 below (Klos 2018, Southern Sierra);
  saprock alone 0.12 (Jones & Graham 1993; Rose et al. 2003 — NAMED, San Jacinto / Sierra);
- interbedded sedimentary family (argillite, greywacke): Rivendell's `S_max` 280 ± 140 mm over its 4–12 m reservoir, ≈ 0.02–0.07
  per metre (NAMED, Rivendell);
- fresh massive rock: matrix ≤ 1 % porosity (Graham 2010) — only joints hold water; with no joint spacing or aperture held, `S_rock`
  ≈ 0 there [M; §5 gap 3];
- the game's soil θ (0.15, Manabe after Palmer) and Earth's 0.20 (Graham) differ; the bench keeps the game's.

**C. The weathered zone's thickness `H_w`** — the missing input. In order of lawfulness:
1. **Rempe & Dietrich 2014's drainage law** per cell: `H = Z_s − Z_b`, with `Z_s` the cell's height over the channel it drains to,
   `x` its distance from the divide along the flow path, `L` the divide-to-channel length, `C_o` the solve's erosion (= uplift),
   and `k/φ` of the fresh rock per family (NAMED: Rivendell argillite ≈ 10⁻¹⁷ m², Coos Bay greywacke ≈ 10⁻¹⁸ m²; NONE for the
   crystalline, weak/fissile or carbonate families). Closed form and cheap; the drainage the 16 m tiles already hold gives `Z_s`,
   `x`, `L`. Out of its domain on threshold and glaciated slopes; ill-conditioned in `k/φ` (§2.10).
2. **The glacial reset**: where the glacial epoch's ice cut deeper than `H_w`, the weathered zone is gone; only post-glacial
   fracturing (sheeting joints, frost cracking) remains (Klos 2018 for the high Sierra; Anderson et al. 2013 [2]) — the glacier
   stand's slopes likely fall here.
3. **Pelletier 2016 / Fan 2013** (regolith = water table depth ÷ 2): global but a groundwater solve — not per cell.

**D. What the law predicts** [M, with the readings it must meet].

| Ground | `H_w`, `S_rock` | Against a dry-season `S_R` of ~180 mm (the code's 500/500 mm example) | Earth reading |
|---|---|---|---|
| Steep granite or metamorphic mountainside, unglaciated, deeply weathered | 10–30 m; 300–1 500 mm | `w2 = S_R`: closed forest even where the soil law reads bare | Rivendell 89 % at ~27° on 30–75 cm soil; Sierra P301 |
| Soil-mantled slope | soil + 3–8 m saprolite; 200–700 mm | closed forest (today's) | Duff Creek, Dinkey Creek 64–68 % |
| Thin weathered zone (impermeable mélange, low-P granite) | 1.5–3 m; 100–200 mm | `w2 < S_R`: open woodland/savanna | Central Belt 21 %; Bald Mountain 6 % |
| Fresh massive rock (glacially scoured, dome) | ~0; joints only | trees only in joints; open to bare | ~45 % of Bald Mountain Granite bare; domes |

The climate decides how much the rock matters: where rain and demand are in phase (humid, cool), `S_R` is tens of mm and even
jointed rock closes the canopy (Stocker's small `S₀` at high latitudes); where they are out of phase — the home planet's 55° tilt
— the rock's storage decides, as in Hahm's Mediterranean belts.

**E. Steepness itself.** No published slope limit for trees exists (Larson's cliff forests); on threshold slopes the outcrop share
rises gradually with erosion while the forest thins (Milodowski; DiBiase 2012). Two lawful terms could follow later: the
landslide scar share `E·RevT/h̄` (§2.14; named RevT and h̄) and, on vertical faces, the joints' share (needs a fracture spacing).

**F. Determinism and cost.** Every term is a closed form of held fields, except `H_w`'s `k/φ` (a named constant per family) and
the ice's cut (§5). `deep_share` is the costly step (a stepped bucket, cached per node by `(w1, water, air)`): `w2` joins the key,
quantised like the water (5 % in its logarithm) — a bench reading of the canopy plane's build time is owed.

**G. Stated choices that remain.** (1) θ per grade and family (NAMED, §B). (2) `k/φ` per family (NAMED, two sedimentary values
only). (3) The roots reach the weathered zone's base (Klos, Rempe readings). (4) Nutrients ignored (Hahm 2014, Callahan 2022 —
§5). (5) Winter saturation of a thin zone ignored (Hahm 2019's second mechanism).

---

## 5. Open gaps

1. **`H_w` has no law the game can close today.** Rempe & Dietrich's `k/φ` exists for two Franciscan rocks; nothing for the
   crystalline basement the glacier stand stands on, the weak/fissile family or carbonates; the law's domain excludes threshold
   and glaciated slopes. The four hypotheses (§2.12) overprint and none is complete.
2. **The ice's cut per point.** The 8 km solve integrates the glacial epoch's ice cut (`solve::GLACIAL_EPOCH_YR`); whether a
   per-node cut or a former-ice word is stored for the fine levels to read is unverified — needed for the reset (§4 C2).
3. **Joint spacing and aperture per rock family** — not held (`rocks_by_law_design.md`); needed for fresh rock's storage and for
   Liu 2019's crack law. Bai & Pollard 2000 (spacing ≈ bed thickness) covers layered rock only.
4. **θ for other rocks**: basalt, limestone (karst: Liu 2019, Schwinning 2008 [2]), quartzite, schist — no reading taken here.
5. **Nutrients (bedrock P)**: Hahm 2014's sharpest contrasts follow P and weatherability; the game has no nutrient law.
6. **The soil law's own calibration**, a reading beside this question: the node uses `P₀` 77 m/Myr (Tennessee Valley), the fine
   level 268 m/Myr (Oregon); Heimsath 2012 and Larsen 2014 find the bare/soil threshold moves with steepness and rain. Whether the
   glacier range's exposure 1.00 is right is the soil law's question, not the forest's.
7. **Deficit methods are lower bounds** where rain and demand are in phase (McCormick); the game's `S_R` inherits that.
8. **Unread at source**: Liu 2019, Schwinning 2010, Jones & Graham 1993, Witty 2003, Rose 2003, Hubbert 2001, Sternberg 1996,
   Arkley 1981, Zwieniecki & Newton 1996, DiBiase 2012, Heimsath 2012, Larsen 2014, Hovius 1997, Fan 2013, Fan 2017, Pelletier
   2016 (the paper; the DAAC guide read), Lebedeva & Brantley 2013, Bazilevskaya 2013, Anderson et al. 2013, Dralle et al. 2018,
   Larson et al. (cliff ecology), Sandel & Svenning 2013, Callahan et al. 2019, Gabet et al. 2015, Ohkubo 2007 (abstract only).

---

## 6. Bench plan (renders decide — B246; maps only as support)

1. **The span first, before any `H_w` law.** At the glacier stand's poses (`far_s_ctl`, `far_s_oct25`'s south view at 4 000 m) and
   at 30 m, 150 m, 1 km and 10 km, render the law with `H_w` bracketed by the Earth readings: (a) fresh rock, joints only (`S_rock`
   0); (b) thin zone 3 m (Central Belt / Bald Mountain); (c) thick zone 20 m (Rivendell / Sierra P301); beside today's (`w2 = S_R`)
   and the soil-only try. The owner sees what each end of the evidence draws before a thickness law is chosen.
2. **Then the chosen `H_w` law** (Rempe & Dietrich with the named `k/φ`, plus the glacial reset if the ice's cut is held), the
   same poses, a side view from ridge to valley (the zone thickest under ridges, the forest densest there in a dry season), and a
   soil-mantled stand (`core_sheet`) and a dry stand (the savanna) to show nothing else moves.
3. **Maps** of `H_w`, `S_sub`, `S_R`, `S_sub/S_R`, and the tree share before/after at the three stands; the planet's forest
   extent (today 14.5 % closed by Walter's layers, B295) and its change.
4. **Readings, not targets** (B38): Hahm 2019's 89 / 21 %; Hahm 2014's 6 / 64–68 %; Callahan's ×5; Rempe's 280 ± 140 mm;
   Stocker's 37 % beyond 2 m soil; McCormick's bedrock-majority storage; Neely's 21–48 % bare rock over 35°.
5. **B233**: the `H_w` field comes from relief and drainage, never node squares — the longest axis-aligned run of the forest's
   edge read as in `ecotone_sources.md` §10.1. **Cost**: the canopy plane's build time per 16 m tile before and after.

---

## Sources

- Rempe, D. M. & Dietrich, W. E. 2018, *Direct observations of rock moisture, a hidden component of the hydrologic cycle*, PNAS
  115, 2664–2669, doi:10.1073/pnas.1800141115 [S; https://par.nsf.gov/servlets/purl/10401612].
- Hahm, W. J., Rempe, D. M., Dralle, D. N., Dawson, T. E., Lovill, S. M., Bryk, A. B., Bish, D. L., Schieber, J. & Dietrich, W. E.
  2019, *Lithologically controlled subsurface critical zone thickness and water storage capacity determine regional plant community
  composition*, Water Resour. Res. 55, 3028–3055, doi:10.1029/2018WR023760 [S; https://par.nsf.gov/servlets/purl/10401610].
- McCormick, E. L., Dralle, D. N., Hahm, W. J., Tune, A. K., Schmidt, L. M., Chadwick, K. D. & Rempe, D. M. 2021, *Widespread
  woody plant use of water stored in bedrock*, Nature 597, 225–229, doi:10.1038/s41586-021-03761-3 [S;
  https://par.nsf.gov/servlets/purl/10402942]. Dralle, D. N. et al. 2018 (the snow-aware deficit method, as McCormick cites it) [2].
- Stocker, B. D., Tumber-Dávila, S. J., Konings, A. G., Anderson, M. C., Hain, C. & Jackson, R. B. 2023, *Global patterns of water
  storage in the rooting zones of vegetation*, Nat. Geosci. 16, 250–256, doi:10.1038/s41561-023-01125-2 [S, accepted manuscript;
  Europe PMC PMC10005945].
- Klos, P. Z. et al. 2018, *Subsurface plant-accessible water in mountain ecosystems with a Mediterranean climate*, WIREs Water 5,
  e1277, doi:10.1002/wat2.1277 [S; https://escholarship.org/uc/item/9n73p87j].
- Graham, R. C., Rossi, A. M. & Hubbert, K. R. 2010, *Rock to regolith conversion: producing hospitable substrates for terrestrial
  ecosystems*, GSA Today 20(2), 4–9 [S; https://rock.geosociety.org/gsatoday/archive/20/2/article/i1052-5173-20-2-4.htm;
  its erratum: the rates printed in m are mm]. Jones, D. P. & Graham, R. C. 1993, SSSA J. 57, 256–261 [2]. Witty, J. H. et al.
  2003, Geoderma 114 [2]. Rose, K. L., Graham, R. C. & Parker, D. R. 2003, Oecologia 134, 46–54 [2]. Hubbert, K. R., Graham, R. C.
  & Anderson, M. A. 2001, SSSA J. 65, 1255–1262 [2]. Sternberg, P. D. et al. 1996, Geoderma 72, 89–98 [2]. Arkley, R. J. 1981,
  SSSA J. 45, 423–427 [2]. Zwieniecki, M. A. & Newton, M. 1996, Can. J. For. Res. 26, doi:10.1139/x26-150 [2]. Stone, E. L. &
  Kalisz, P. J. 1991, For. Ecol. Manage. [2]. Schwinning, S. 2010, *The ecohydrology of roots in rocks*, Ecohydrology 3, 238–245,
  doi:10.1002/eco.134 [2]; Schwinning, S. 2008, Oecologia 158, 373–383 [2].
- Hahm, W. J., Riebe, C. S., Lukens, C. E. & Araki, S. 2014, *Bedrock composition regulates mountain ecosystems and landscape
  evolution*, PNAS 111, 3338–3343, doi:10.1073/pnas.1315667111 [S].
- Callahan, R. P. et al. 2022, *Forest vulnerability to drought controlled by bedrock composition*, Nat. Geosci. 15, 714–719,
  doi:10.1038/s41561-022-01012-2 [S, accepted manuscript; https://par.nsf.gov/servlets/purl/10436373].
- Milodowski, D. T. 2016, *Erosion, Vegetation and the Evolution of Hillslopes in Upland Landscapes*, PhD thesis, University of
  Edinburgh (ch. 3 = Milodowski, Mudd & Mitchard 2015, Ecology 96, 31–38, doi:10.1890/14-0649.1) [S, thesis;
  https://era.ed.ac.uk/bitstreams/94e86555-754e-4358-a5cc-19a6b346dfcd/download]. Gabet, E. J. et al. 2015 [2].
- Rempe, D. M. & Dietrich, W. E. 2014, *A bottom-up control on fresh-bedrock topography under landscapes*, PNAS 111, 6576–6581,
  doi:10.1073/pnas.1404763111 [S; https://par.nsf.gov/servlets/purl/10401563].
- St. Clair, J. et al. 2015, *Geophysical imaging reveals topographic stress control of bedrock weathering*, Science 350, 534–538,
  doi:10.1126/science.aab2210 [S].
- Riebe, C. S., Hahm, W. J. & Brantley, S. L. 2017, *Controls on deep critical zone architecture: a historical review and four
  testable hypotheses*, Earth Surf. Process. Landforms 42, 128–156, doi:10.1002/esp.4052 [S; https://par.nsf.gov/servlets/purl/10098729].
  Lebedeva, M. I. & Brantley, S. L. 2013, ESPL 38 [2]. Anderson, R. S., Anderson, S. P. & Tucker, G. E. 2013, ESPL 38 [2].
  Bazilevskaya, E. et al. 2013, ESPL 38, *Where fast weathering creates thin regolith and slow weathering creates thick regolith* [2].
- Pelletier, J. D. et al. 2016, J. Adv. Model. Earth Syst. 8, doi:10.1002/2015MS000526 [2]; ORNL DAAC guide, *Global 1-km
  Gridded Thickness of Soil, Regolith, and Sedimentary Deposit Layers*, doi:10.3334/ORNLDAAC/1304 [S]. Fan, Y., Li, H. &
  Miguez-Macho, G. 2013, Science 339, 940–943 [2]. Fan, Y. et al. 2017, PNAS 114, 10572–10577 [2].
- DiBiase, R. A., Heimsath, A. M. & Whipple, K. X. 2012, ESPL 37, 855–865 [2]. Heimsath, A. M., DiBiase, R. A. & Whipple, K. X.
  2012, Nat. Geosci. 5, 210–214, doi:10.1038/ngeo1380 [2]. Larsen, I. J. et al. 2014, *Rapid soil production and weathering in the
  Southern Alps, New Zealand*, Science 343 [2]. Neely, A. B. et al. 2019, EPSL 522, 186–197 [S, in `rock_sources.md`]. Hovius, N.,
  Stark, C. P. & Allen, P. A. 1997, *Sediment flux from a mountain belt derived by landslide mapping*, Geology 25 [2].
- Liu, H. et al. 2019, *Rock crevices determine woody and herbaceous plant cover in the karst critical zone*, Sci. China Earth Sci.
  62, 1756–1763, doi:10.1007/s11430-018-9328-3 [2, abstract].
- Larson, D. W., Matthes, U. & Kelly, P. E., *Cliff Ecology: Pattern and Process in Cliff Ecosystems*, Cambridge University Press
  (1999/2000) [2].
- Ohkubo, T. et al. 2007, *Spatial pattern of landslides due to heavy rains in a mixed Dipterocarp forest, North-Western Borneo*,
  Tropics 16, 59–70, doi:10.3759/tropics.16.59 [S, abstract].
- Sandel, B. & Svenning, J.-C. 2013, Nat. Commun. 4 [2].
- Wang-Erlandsson, L. et al. 2016, Hydrol. Earth Syst. Sci. 20, 1459–1481 [S, in `canopy_cover_sources.md`].
