# The cover's base, the outcrop rule and the basement's own look: sources (ruling B222)

A read-only literature study. Scope (B222): the sedimentary cover's thickness and its base, the outcrop rule, the look
of crystalline basement, beds tilted by uplift, rifts and lavas, and bodies without sediment. Folded collision belts are
the companion study's (`folded_belt_structure_sources.md`) and are not covered here. Already covered and not repeated:
`2026-10-06/platform_margin_research.md` (margins), `2026-11-06/bed_thickness_sources.md`,
`2026-11-06/layered_cliff_sources.md`, `2026-11-07/rock_mass_strength_sources.md` (Culmann, the rock families, Martel's
sheeting criterion).

**Marks.** [S] = I read the full text (PDF text extracted and searched, or the page quoted through the fetch tool,
noted where so). [2] = an abstract, a catalogue record, or another paper's restatement (named). [A] = my arithmetic,
with its inputs. [M] = from memory, not checked against a source this session. Every Earth number below is a
**reading** or a **named calibration**, never a target (B38).

**Behind bot walls or unreadable this session:** McKenzie 1978 (the USP mirror needs a login); Goehring, Mahadevan &
Morris 2009 (PMC browser check); Hartmann & Moosdorf 2012 (Wiley PDF refused); Weissel & Karner 1989 (the course-site
copy would not open); the USGS lava-thickness paper (HTTP 403); NAP *Sea-Level Change* (redirect loop); DeCelles &
Giles 1996 and DeCelles 2012 (the USGS FTP copy returned HTML). Each of these is used only at [2].

---

## 0. The answer in brief

1. **The cover's base is a surface fixed in the rock (an unconformity).** Only rock uplift and subsidence move it.
   Erosion and deposition move the ground surface past it. At a point, the rock is cover where the point stands over the
   base and basement where it stands under it. This is the outcrop rule (K3 law 7). It needs **one new per-node
   field**: the base's height (§8). Tilt (K3 law 5) is the same marker's gradient. It is not a second law.
2. **No published law gives the cover a plate carried before its last raise.** That cover is history. The laws give the
   cover made **since** the raise: thermal sag (McKenzie 1978; Sleep 1971), rift and margin subsidence (McKenzie), and
   foreland flexure (Garfunkel & Greiling 2002). Each is filled by the solve's own sediment budget. The solve already
   computes the erosion (`removed`), the closed-basin deposit, the uplift and the flexural rebound. It computes none of
   the three subsidence laws, and it lays no rock on shelves (`to_sea` is only counted).
3. **The basement is not bedded.** On Earth it is a mosaic of massive plutons (about a third of exposed crystalline
   rock) in foliated gneiss. It has sheet joints under convex ground. Its landscapes are plains with residual hills
   (inselbergs) and hilly etch surfaces. The game has no gneiss substance. Today the "CrystallineBasement" province draws
   138 m beds of slate, marble, granite and quartzite over all stable dry continent: two defects in one.
4. **"RiftBasalt" mixes four settings:** continental rifts, mid-ocean ridges, island arcs, and (missing) flood basalts.
   A continental rift is tilted basement blocks under sediment fill, not lava. Flood-basalt beds are 8–17 m flows, not
   138 m beds.
5. **The airless moon gets no beds.** It has metres of regolith over a 1.5–2.5 km megaregolith of breccia. Layering
   shows only in the walls of lava-filled basins (2–20 m flows), and the home moon has none.

---

## 1. What the game holds (grounding only)

| Quantity a cover law needs | Where it is | Ships to clients? |
|---|---|---|
| Erosion so far, per node | `MacroSolve::removed` (sixteenths) | no, solve state |
| Rock laid in closed hollows and lakes | `deposit_basins` raises `z`; `laid` (lakes, since joining) | no |
| Rock reaching the sea | `DepositReport::to_sea`, a SUM only, never laid anywhere (`solve.rs` ~2343) | no |
| Tectonic uplift (belts, arcs, ridges; trench and rift subsidence negative) | `Land::uplift`, `uplift_m` profiles, the belts' wedges | no |
| Flexural rebound of net removal (a filled basin sinks) | `pending`, `rebound_carry`, smoothed at the flexural parameter | no |
| Each plate's raise time (the landscape's time) | `raise_times` (reworking law, B45) | no |
| Crust share, boundary kind and distance | `Land::crust`, `kind`, `boundary_m` | no |
| Province | `Row::province` (1 B) | **yes** |
| Node height | `Row::z_m` | **yes** |
| Elastic thickness, gravity, densities | charter words, `land.rs` constants | yes (charter) |
| Bed thickness | `StrataTable::sediment_m` (body draw; 2 beds a 138 m cycle on the home planet) | yes |

So a client can compute nothing about the cover's thickness or base from what it holds (K3 law 7 says the same; A6 in
`ground_step_design.md` §4.4).

---

## 2. Q1: The cover's thickness

### 2.1 What makes cover: accommodation filled by supply

- A sedimentary pile records **subsidence**. Backstripping removes the sediment's own isostatic load to give the
  "tectonic subsidence", the hole that water alone would have filled (Steckler & Watts 1978) [2: Xie & Heller 2009,
  read S]. Royden, Sclater & Von Herzen 1980 state the Airy relation between the sediment-loaded and water-loaded
  subsidence of a plate [S] (their eq. 3; the equation image is not in the text layer).
- [A] Under Airy, sediment filling to the water's level multiplies the water-loaded subsidence by
  `(ρm − ρw)/(ρm − ρs)`. With ρm 3 330 and ρw 1 030 kg/m³ the factor is 2.77 at ρs 2 500 and 2.23 at ρs 2 300. On an
  airless body ρw → 0, so the factor is ρm/(ρm − ρs). Gravity cancels.
- Cratonic basins and platforms are filled with shallow-water and terrestrial rock: "sedimentation kept pace with
  tectonic subsidence throughout" (Allen & Armitage 2012) [S]. So on land, **cover thickness ≈ the sediment-loaded
  subsidence, where the supply suffices**.

### 2.2 Stretched basins and passive margins: McKenzie 1978, Sleep 1971

- **Law** (McKenzie 1978, as restated in full by Angevine, Heller & Paola 1990 ch. 4 [S] and by Royden et al. 1980
  [S]). Instantaneous uniform stretching by β gives a syn-rift subsidence
  `S_i = a(1 − 1/β)[(ρm − ρc)(tc/a)(1 − αT1·tc/(2a)) − αT1·ρm/2] / [ρm(1 − αT1) − ρw]`
  (written here as subsidence, positive down; Royden et al.'s eq. 1a, "McKenzie, 1978, equation 1", carries a leading
  minus as an elevation change). It then gives a post-rift thermal subsidence
  `S_t(t) = E0·(β/π)·sin(π/β)·(1 − e^(−t/τ))`, with `E0 = 4aρmαT1/(π²(ρm − ρw))` and `τ = a²/(π²κ)`
  (Angevine eq. 4.10–4.11 [S]).
  - Angevine's constants [S]: ρ0 3 330 kg/m³, αv 3.28 × 10⁻⁵ K⁻¹, T1 1 333 °C, κ 8 × 10⁻⁷ m²/s, ρc 2 800, ρw 1 000.
    They give "τ = 62.8 My", and "initial subsidence will occur as long as the initial crustal thickness is greater than
    17.2 km". The approximation is "valid as long as β < 4 but will work for β > 4 if t > 20 My" [S].
  - [A] a = 125 km gives τ 62.7 Myr and E0 3 207 m (McKenzie's ~3.2 km). a = 200 km gives τ 160 Myr and E0 5 131 m.
  - [A] Water-loaded final thermal subsidence at a = 125 km: β 1.2 → 0.61 km; β 1.5 → 1.33 km; β 2 → 2.04 km.
    Sediment-filled (×2.77): 1.70, 3.68 and 5.66 km. Syn-rift at tc 35 km, β 2: 2.17 km water-filled, 6.8 km
    sediment-filled. A β = 2 margin therefore holds about 12 km of sediment. The COST B-2 well on the New Jersey margin
    "penetrates only 4.8 km of an estimated 12.8-km-thick sedimentary sequence" (Angevine [S]).
- **Sleep 1971**: subsidence of the US Atlantic shelf, corrected for sediment loading, decays exponentially with a time
  constant of ~50 Myr [2: Royden et al. 1980, S]. Royden et al. find "approximately an exponential decay with time
  constant ~60 m.y." for margins older than 60 Myr [S].
- **Readings.** Passive-margin tectonic subsidence "typically continues for more than 150 m.y.", and its maximum "varies
  up to 4 km, in part depending on distance seaward of the hinge zone". Synrift stretching factors under 2 are common
  and "increase seaward to the point of continental rupture" (Xie & Heller 2009 [S]). On the northern US Atlantic margin
  the sediment volume is about 580 000 km³ (Weed et al. 1974 [S]).

### 2.3 Cratonic (intracratonic) basins and platforms

- **Readings** (Allen & Armitage 2012 [S]):
  - zero-isopach areas run from 10⁵ km² (Anglo-Paris Basin) to 3.5 × 10⁶ km² (West Siberia);
  - cross-sections are "simple saucers, lacking major syn-tectonic faults", with sediment "typically less than ca.
    5 km", and 6–7 km in the West Siberian, Illinois and Paraná basins;
  - subsidence lasts hundreds of Myr and is "sub-linear to gently negative exponential";
  - North American cratonic basins filled at 20–30 m/Myr (Sloss 1988). The platform beside them (the Transcontinental
    Arch) "accumulated ca. 1 km of sediment between Cambrian and Permian, at a rate of 3–4 m/Myr".
- Xie & Heller 2009 [S]: intracratonic basins are ">150,000 km²", subside for ">200 m.y.", and "in most compiled cases
  tectonic subsidence is less than 2 km". Their curves are "approximately exponential … but most lack a rapid initial
  subsidence phase". They match McKenzie post-rift curves for β 1.1–1.5 and lithosphere 125–200 km. "Thermal decay
  constants increase as the square of lithosphere thickness."
- **Law** (Allen & Armitage 2012 [S]; Armitage & Allen 2010 [2]): low-strain-rate stretching (~10⁻¹⁶ s⁻¹) of thick
  (~200 km) lithosphere, then cooling. Measured stretch factors are "1.05 to 1.2 in the Hudson Bay" and "<1.6 in the
  West Siberian Basin". Simple instantaneous extension of 200 km lithosphere "produces subsidence that continues for
  more than 250 Myr". Both are McKenzie's law with a thick plate. Other proposed drivers (dynamic topography, phase
  changes, in-plane buckling) are named in the same chapter and stay open [S].
- [A] With a = 200 km and β 1.2, the sediment-filled thermal sag is about 2.7 km. That matches the reading of ≤5 km.

### 2.4 Foreland basins: flexure under the belt's load

- **Law** (Garfunkel & Greiling 2002 [S], after Hetényi and Nadai): the foreland is a plate bent by the wedge's load.
  - The flexural parameter α runs "from less than 40 km for young and hot lithosphere to more than 100 km for old and
    cold lithosphere".
  - For a line load on a semi-infinite plate, the deflection "decreases to zero at a distance varying between 1.57α to
    2.35α from the load". Beyond it "a low bulge forms, its width being απ".
  - "The frontal 150 km of the loads govern the flexure". "Water-filled basins are 20%–30% narrower and 15–25%
    shallower than sediment-filled basins".
  - Their appendix gives the closed forms (their eqs. A3–A7) for building the deflection under any load profile.
- **Readings**: the maximum foreland tectonic subsidence in compiled curves is about 3 km, and orogens load for "a few
  tens of millions of years" (Xie & Heller 2009 [S]). The four depozones (wedge-top, foredeep, forebulge, back-bulge)
  are DeCelles & Giles 1996 [2: via Garfunkel & Greiling and Xie & Heller].
- [A] Home planet: Te 36 789 m, g 9.818 m/s², E 70 GPa, ν 0.25 (`land.rs`) give D 3.10 × 10²³ N·m. With Δρ 800
  (sediment fill), α = 112 km: the foredeep reaches zero 176–263 km from the load and the bulge is about 350 km wide.
  With the game's Δρ 500, α = 126 km.
- **Game gap.** The belts rise kinematically. Their load never bends the foreland, so the solve makes no foredeep for
  its rivers to fill.

### 2.5 The deep ocean floor

- **Reading and named calibration** (Straume et al. 2019, GlobSed [S]):
  - the oceans hold about 3.37 × 10⁸ km³ of sediment;
  - for crust under 82 Myr and latitude under 72° the mean is 267 m (σ 140 m);
  - the world fit is `Z = √τ·(53.02 − 2.46|φ| + 0.045φ²)` m, with τ the crust age in Ma and φ the latitude (their eq. 2
    and Table 4, "World" row [S]).
  - [A] 10 Myr at the equator gives 168 m; 100 Myr at 60° gives 674 m.
  - Pelagic rain depends on Earth's biology, so on another body this is a named Earth calibration, not a law.
- The game knows no crust age. [A] Distance from the ridge over the plate's spreading speed would give it, but neither
  ships.

### 2.6 Global readings (never targets)

- Laske & Masters 1997, a 1° × 1° sediment-thickness map; updated inside CRUST1.0 (Laske et al. 2013) [2: Laske's
  IGPP pages]. Usable as a reading per crust type, as `platform_margin_research.md` did for crust thickness.
- GLiM (Hartmann & Moosdorf 2012): "64 % sediments (a third of which is carbonates), 13 % metamorphics, 7 % plutonics,
  and 6 % volcanics, and 10% are covered by water or ice" of the mapped land surface [2: the PANGAEA record's
  abstract]. Dürr et al. 2005 give acid plutonics 7.23 %, basic plutonics 0.20 %, "Precambrian basement" 11.52 % and
  metamorphics 4.07 % of the continents [2: EarthRef record]. Blatt & Jones 1975 is the classic count; its full text
  was not reached.
- Ronov: sediment covers about 80 % of the land (Ronov 1982) and totals ~790 × 10⁶ km³ [2: a search snippet of the NRC
  *Sea-Level Change* volume, not read; treat as unverified].
- **The Great Unconformity** (Keller et al. 2019 [S]): "Earth's sedimentary cover necessarily rests at depth upon igneous
  or metamorphic crystalline basement". The contact is often "a spatially abrupt and temporally correlated exposure
  surface", exposed "most dramatically at the sharp nonconformity between the Paleoproterozoic Vishnu Schist and Cambrian
  Tapeats Sandstone". Preserved sediment flux rises from ~0.2 km³/yr (Proterozoic) to ~1 km³/yr (Phanerozoic).
  Their glacial hypothesis needs 3–5 km of mean continental erosion; others dispute that number (Eos coverage [2]).

### 2.7 Which law gives the cover at a point from what the macro solve computes

The budget at a node, since the plate's raise (the solve's own time window):

`C(x) = C_pre(x) + D(x) − E_c(x)`, where `E_c ≤ C_pre + D`, and any excess erosion cuts basement.

| Term | Law | Does the solve compute it? |
|---|---|---|
| `D`, laid in closed hollows and lakes | the deposit (B51, B54, B56) | **yes** |
| `D`, accommodation by thermal sag after the raise | McKenzie 1978 / Sleep 1971 with the plate's lithosphere (τ ∝ a²) | **no**: a new uplift-field term; β a named history scatter (Allen & Armitage: 1.05–1.5) |
| `D`, rift and margin subsidence | McKenzie syn-rift + post-rift; β from the margin's own necking stretch (`NECKING_STRETCH` 0.21 → β 1.21) | **no**: the rift profile is a kinematic bump today |
| `D`, foredeep | flexure under the belt's load (Garfunkel & Greiling; Te known) | **no**: the belt is no load today |
| `D`, shelf and slope wedge | the to-sea rock laid seaward (e.g. a prograding-delta diffusion law, Kenyon & Turcotte 1985 [M]; research owed) | **no**: `to_sea` is only summed |
| `E_c` | the stream-power sweeps | **yes** (`removed`) |
| `C_pre`, cover inherited at the raise | **no law**: an unrecoverable history (T9) | a named Earth calibration, or zero |

`C_pre` readings for a named calibration (owner's choice, Q1 below):
- platform about 1 km (Sloss's Transcontinental Arch) [S via Allen & Armitage];
- cratonic basins ≤5 km [S];
- passive margins about 4 km tectonic, ~10–13 km sediment [S];
- the CRUST1.0 map by crust type (to be read).

---

## 3. Q2: The outcrop rule

### 3.1 The contact is a surface; the trace is its intersection with the ground

- A planar contact crossed by a valley traces a V. The V points down-dip, except where the bed dips more gently than
  the valley floor. A horizontal contact follows the contours, and a vertical one runs straight across (the "rule of
  V's"; SERC *Visible Geology* teaching material, U. Oregon outcrop-pattern pages [2]). This is pure geometry. The
  game gets it for free if the rock at a point is decided by comparing its radius with one base surface.
- An **outlier** is a remnant of younger cover surrounded by older rock: a mesa or butte cut off from the cover. An
  **inlier** is older rock surrounded by younger: a basement window in a valley floor [M; standard definitions].

### 3.2 Where shields show basement: erosion since the last uplift passed the cover

- Green, Lidmar-Bergström, Japsen, Bonow & Chalmers 2013 [S] (*Stratigraphic landscape analysis*):
  - "Basement is defined here as denuded metamorphic and granitic rocks of different orogenies, while cover rocks are
    undeformed sedimentary or volcanic strata resting directly on basement."
  - The Baltic Shield's flat Sub-Cambrian Peneplain is identified "by the aid of remnants of cover rocks". It "extends
    for 700 km along the east coast of Sweden" and "can be followed as an inclined surface in boreholes and on seismic
    profiles for more than 400 km and down to over 4000 m below sea level offshore".
  - "A re-exposed peneplain in basement rocks can be identified at its contact with the cover rocks. Its characteristic
    topography … and inclination can be followed from below its cover."
  - Close to its cover the exhumed surface "is everywhere extremely flat". The sub-Cambrian surface has shallow
    (≤5 m) kaolinitic saprolite. The hilly sub-Mesozoic etch surfaces have up to 200 m relief and saprolite up to 60 m.
- So the shield is where the uplift since the cover was laid, and the erosion that followed, exceeded the cover's
  thickness. The base, tilted by that uplift, can be followed under the cover. This is the outcrop rule stated by the
  geologists who map it.
- **Consequence for the drawing.** Near a cover edge, basement exposed only recently stands on the old unconformity: a
  flat, gently tilted stripped plain, because hard basement under soft cover is stripped down to the contact. With
  per-point erodibility read from cover or basement (B202's per-point bed K), the 128 m and 16 m solves should make this
  themselves. It is a bench check, not a separate rule.

### 3.3 Canyons

- Grand Canyon (NPS *Life & Geology* brochure [S]): "The canyon walls reach about 5,000 feet (1,500 m) below the rim to
  the river". "Vishnu basement rocks line the walls of the Inner Gorge". "The oldest rocks lie more than 3,000 feet
  (900 m)" below the rim. The Great Unconformity is the Tapeats-on-Vishnu contact (Keller et al. [S]).
- Rule [A]: a valley shows basement where its incision below the node's mean surface exceeds the cover remaining there,
  `z − B`. The plateau beside it keeps its cover.

### 3.4 Status

- The outcrop rule as "radius against one base surface" is the published geometric construction (V's, inliers,
  outliers, exhumed unconformities).
- Its one physical input is where the base stands (§2.7 and §5). That is solve state, so it must ship (§8).

---

## 4. Q3: The basement's own look

### 4.1 What basement is made of (readings)

- Of exposed crystalline rock [A]: GLiM 7 % plutonics against 13 % metamorphics → 35 % plutonic. Dürr et al. 2005:
  (7.23 + 0.20)/(7.23 + 0.20 + 11.52 + 4.07) → 32 % plutonic [2 sources]. **About a third massive plutons, two thirds
  foliated or banded metamorphic rock.**
- In Archean granite–greenstone terranes, granite–gneiss areas are 70–90 % [2: a book-chapter excerpt]. "The proportion
  of greenstones … diminishes with deeper levels of exposure", and the structure is "alternating granitoid-cored domes
  and volcanic-dominated keels" (Thurston 2015, *Geoscience Canada* 42 [2: abstract]). East Pilbara's dome-and-syncline
  pattern has "high-amplitude (minimum 15 km), long wavelength (120 km)" geometry (Van Kranendonk et al. 2004 [2]).

### 4.2 Plutons: size and spacing

- **Shape law** (empirical, published): thickness T = b·L^a. Cruden & McCaffrey 2001 give a ≈ 0.6, b ≈ 0.6 (km)
  [2: abstract]. McCaffrey & Petford 1997 give a = 0.80 ± 0.20 for plutons [2]. Plutons are tabular, much wider than
  thick. For the ground's look only the plan size matters.
- **Spacing**: no accepted law. Archean pluton arrays are spaced 65–90 km (Rickard, abstract [2]). Batholith centres
  sit at ~2 × Moho depth (Loucks, EGU 2026 abstract, single author [2]). The Rayleigh–Taylor or convection reasoning
  behind both is contested. Rickard & Ward 1981 read crustal thickness from pluton and volcano spacing [2]. **A named
  Earth calibration at most.**

### 4.3 Foliation

- Steep foliation and keels are the granite–greenstone style (Thurston; Marshak et al. 1992 in *Nature* [2]). The
  attitude records the old orogen's kinematics. Under the cover nothing in the game's present state computes it.
- Strike and dip are therefore **history**: per plate, a seed identity choice under T9 (like the tilt). Or they come from
  the old belt's orientation if the game ever records one (A5 asks for strike and dip).
- It shows on the ground as the structural grain: ridges, slabs and elongated lakes along strike [M]. It also shows as
  banding in the texture.

### 4.4 Joints in massive basement

- **Sheet joints**: Martel 2006's criterion (already in `rock_mass_strength_sources.md`). Martel 2017 (*JSG* 94):
  "best developed beneath domes, ridges, and saddles" [2: abstract].
- Sheets **thicken downward**. In New England quarries sheet structure reaches ~43 m (Crotch Island) and ~53 m (Quincy)
  (Dale, via a quarry-history site [2]). Jahns 1943 is the classic study [2: record only].
- Orthogonal joint sets cut the rest of the basement. Their spacing in plutons was not read this session [M]. The
  earlier note's joint-spacing laws are for bedded rock.

### 4.5 What a shield hillside looks like (readings)

- Relief classes for basement terrain, glaciated Fennoscandia (Lidmar-Bergström 1995 via Green et al. 2013 [S]):
  "pediplains <20 m, inselberg plains c. 20–200 m (plain between scattered hills <20 m) and hilly relief c. 20–200 m".
- Under a warm humid climate, basement weathers along fracture zones into kaolinitic saprolite up to 60 m deep, leaving
  "an irregular relief with steep-sided hills" once stripped (Green et al. 2013 [S]).
- These are readings for the 128 m and 16 m benches. The game's soil law S1 and the fine solves should produce them, or
  fail visibly.

### 4.6 Law or calibration

| Quantity | Status |
|---|---|
| Granite share of basement | reading (~1/3); a named calibration if used to set pluton density |
| Pluton plan size distribution | no law read; a named calibration |
| Pluton thickness from length | published empirical law (T ∝ L^0.6–0.8) |
| Pluton spacing | contested; a named calibration (65–90 km Archean) |
| Foliation strike/dip | history: seed identity per plate, or A5 |
| Sheet joints where | law (Martel's curvature criterion; needs a named regional stress) |
| Shield relief classes | readings |

---

## 5. Q4: The tilt by uplift (K3 law 5)

### 5.1 The rule

- Beds are laid level: Steno's original horizontality [M]. A bed is then a passive marker. Its height now is its height
  at deposition plus the **rock uplift** since then. Surface uplift = rock uplift − exhumation (England & Molnar 1990,
  *Geology* 18 [2: abstract and secondary restatements]).
- So "bed index = (r − U_since(x) − datum)/spacing" is the published bookkeeping, if U is the rock uplift (not the
  surface uplift) and the deformation is a vertical displacement field. It fails where blocks rotate (rift dominoes,
  §6.2) and where the crust shortens horizontally (folded belts, the companion study).
- In a basin filled to a level while it subsides, each isochron was level when laid and was tilted by the subsidence
  after it. Older beds therefore dip more steeply into the basin than younger ones (the saucer of Allen & Armitage
  [S]). [A] For a separable sag `S(x,t) = A(x)·g(t)`, the isochron laid at g sits at depth `A(x)(1 − g)` under the
  filled level. So its time coordinate at a point is `g = 1 − (top(x) − r)/A(x)`: beds thicken toward the centre in
  proportion to A. The simpler parallel-bed rule counts beds of constant thickness up from the base.

### 5.2 Which uplift fields tilt beds

| Field | Source | In the game? |
|---|---|---|
| Flexural isostatic rebound of erosion; unloading tilts strata away from eroded highlands and toward loaded basins | the solve's rebound (B45); rift flanks: Weissel & Karner 1989 [2: abstract — "the footwall rift flank flexurally uplifted"] | **yes**, computed and thrown away |
| Belt uplift on its flank | kinematic belts, wedges | **yes** (ARITH ~1.9° in the ground design) |
| Thermal sag: beds dip into cratonic basins | McKenzie / Allen & Armitage | no (§2.7) |
| Foreland flexure: beds dip toward the belt; forebulge | Garfunkel & Greiling | no |
| Dynamic topography: continent-wide tilt | Mitrovica, Beaumont & Jarvis 1989: "a maximum tilt of about 3 km over a horizontal scale near 1400 km" [2: abstract] | no; would need a mantle-flow law |
| Basement fault blocks under cover: monoclines | below | no |

### 5.3 Measured dips (readings)

- US Atlantic Coastal Plain: "Regional dips … typically range from about 3 to 10 m/km (10 to 33 ft/mi). Dips locally may
  be two to three times this normal amount" (Weed et al. 1974 [S]). [A] That is 0.17–0.57°.
- Western Interior dynamic tilt: [A] 3 km / 1 400 km = 2.1 m/km, 0.12°.
- Deccan lava pile: "A mild southerly dip … of 0.5–1°" (Self, Mittal & Jay 2021 [S, quoted through the fetch tool]).
  [A] That is 9–17 m/km.
- [A] The game's own rebound, as a check: ~850 m of rock uplift (0.85 × 1 km of erosion) varying over ~200 km gives
  ~4 m/km, inside the Coastal Plain's range.

### 5.4 Landforms of tilted beds

- Cuesta → homoclinal ridge → hogback form a continuum as the dip steepens. The threshold angles "are arbitrary" and
  differ between textbooks: cuestas ≲10–25°, hogbacks ≳45° in some texts [2: Wikipedia and teaching notes].
  - **No law decides the form.** The form follows from the per-point erodibility of the tilted beds in the fine
    solves. A cuesta's dip slope is the stripped top of a hard bed. Once the bed index reads the marker, B202's
    per-point erodibility should make cuestas emerge. That is a bench check.
- Laramide monoclines: drape folds over steep basement reverse faults (60–75°), with relief up to ~1.5–2.5 km and
  shortening under 1 %. Waterpocket Fold is fitted by trishear with ~3.5 km of slip (GSA abstracts 2002, 2006, 2023;
  Lancaster thesis [2]; trishear: Erslev 1991, *Geology* 19 [M]). A monocline is a step in U(x) a few km wide over a
  buried fault. No field in the game makes one.

---

## 6. Q5: Rifts and lavas

### 6.1 What a continental rift looks like

Leeder & Gawthorpe 1987 [S]:
- Extension makes "tilt blocks and half-grabens bounded by major normal faults".
- Footwall unloading lifts the footwall. "Jackson & McKenzie (1983) calculate this footwall uplift to be around 10% of
  the hanging wall subsidence."
- The form is "the steeper footwall scarp slope and the gentler hanging wall dip slope". Scarp decay "follows a decay
  equation of the error-function type" (Hanks et al. 1984).
- The fill is alluvial fans, axial rivers, lakes and peat. Extinct rift basins "usually lie buried beneath the later
  deposits of the thermal-contraction phase".

So a continental rift is **sediment-filled half-grabens between tilted blocks of pre-rift rock**. Lava is a variant,
not the rule.

### 6.2 Block rotation: a chain of laws

- **Initial fault dip** by Coulomb faulting under Anderson's stress state: dip = 45° + φf/2 [M; Anderson 1951]. With
  Byerlee's μ 0.6–0.85 (the game already reads Byerlee, B144): [A] 60.5–65.2°.
- **Rotation from stretch**: rigid planar dominoes keep their perpendicular spacing p. The horizontal length per block
  is p/sin φ, so β = sin φ0 / sin φ and the beds tilt by θ = φ0 − φ [A from the geometry; the relation is Thompson
  1960 / Wernicke & Burchfiel 1982, M].
  - [A] φ0 60°: β 1.1 → θ 8.1°; β 1.21 (the game's `NECKING_STRETCH`) → 14.3°; β 1.5 → 24.7°; β 1.73 → 30°.
- **Lock-up**: "after about 30 degrees of rotation the original domino faults are no longer in a favorable orientation
  for displacement" and a new high-angle set forms (Chamberlin 1983, NMGS Guidebook 34 [S]). That is consistent with
  β ≈ 1.73 per generation [A].

### 6.3 Block width and fault length

- Fault spacing scales with the brittle layer: Vendeville et al. 1987 (cited in the ground design; not repeated). In
  confined populations, spacing "is linearly related to the mechanical layer thickness", with a minimum spacing near
  0.25 of it (Soliva, Benedicto & Maerten 2006, *JGR* 111 [2]).
- "Border-fault lengths greater than 75 km occur in regions with deep crustal seismicity and relatively high estimates
  of effective elastic thickness (Te > 25 km)". "The elastic lithosphere determines the length, width and style of
  faults" (Ebinger, Jackson, Foster & Hayward 1999, *Phil. Trans. R. Soc. A* 357 [2: abstract]).
- **Rift flanks** rise flexurally (Weissel & Karner 1989 [2]). The game's Te gives the flexure.
- **Status**: the ratio of block width to brittle thickness is a named calibration. The brittle thickness itself
  (the seismogenic depth) could come from a geotherm and a flow law; that is not researched here.

### 6.4 Flood basalts (large igneous provinces)

- **Flow thickness** (Self, Mittal & Jay 2021, *Front. Earth Sci.* 8 [S, quoted through the fetch tool]): from ~3 800
  measurements, the "modal lobe thickness of Deccan formations with abundant 'thin' lava-lobes is 8 m". "The mode for
  sheet-lobe-dominated formations is only 17 m". Medians in other provinces are "generally thicker, in the 8–12 m
  range". Sheet lobes of 75–80 m are rare, and over 100 m exceptional. The piles are "nearly flat" (dip 0.5–1°). A
  drilled Deccan pile is 1 251 m thick (Mishra et al. 2017, cited there [2]).
- **So a flood-basalt "bed" is about 8–17 m**, a named Earth calibration (it depends on lava viscosity and eruption
  rate). It is not the body's 138 m bed spacing. The step-like "trap" topography comes from weathered vesicular
  flow tops against dense cores [M].
- **Columns** (Goehring 2013, *Phil. Trans. R. Soc. A* 371, 20120353 [S]):
  - "columns in lava are typically of order 10–100 cm across";
  - each column grows by striae;
  - a column's size L obeys a Péclet law: Pe = vL/D, with "all columns … the same Pe, which must be of order 1". Lava
    data sit at Pe ≈ 0.15–0.5 (the figure), so "large columns cooled slower than small ones";
  - upper and lower colonnades form in one flow unit;
  - DeGraff & Aydin 1993 (*JGR* 98) and Goehring & Morris 2008 are the primary scaling papers [2: cited there].
  - For the game, columns are far below the 16 m cell: texture and placed form only.

### 6.5 Ocean ridges and arcs

- The ridge crest is bare basalt (pillows over sheeted dikes [M]). Pelagic cover thickens as √age (GlobSed, §2.5). An
  arc is andesitic volcanics and volcaniclastic aprons [M].
- Both are under the sea or are volcanoes (K7). Neither is a stack of 138 m beds.

### 6.6 What "RiftBasalt" should be

`province_of` names RiftBasalt for three cases:
- continental crust sinking where plates pull apart (a rift valley);
- oceanic crust rising at a ridge;
- oceanic crust rising as an arc against an ocean.

Its rocks are andesite, basalt, basalt and gabbro, in beds. By the sources:

| Setting | Cover | Base and basement |
|---|---|---|
| continental rift | syn-rift sediment (sandstone, shale, conglomerate) with local lava flows; post-rift sag sediment over it | pre-rift basement and old cover, tilted by θ in blocks of width ~ the brittle thickness |
| flood-basalt province | flat flows 8–17 m thick | whatever lay under it (a new province, A4) |
| ocean ridge | thin pelagic sediment by √age | basalt and gabbro, unbedded |
| arc | volcanic rocks | — |

---

## 7. Q6: Bodies without sediment

- **Regolith** (metres; already in the ground design via Shoemaker 1969). Mare readings range from 1–6 m (Quaide &
  Oberbeck morphology) to ~12.6 m (Diviner). Highlands read 6–18.5 m [2: abstracts; methods disagree].
- **Megaregolith**: Hartmann 1973 (*Icarus* 18) made the case that the highland crust was "pulverised" to about 2 km
  by the impacts that made its craters [2]. Radar-bright craters imply ~1.5 km (north) to ~2.5 km (south) on the
  nearside (Thompson et al. 2009, *Geology* [2]). Basin ejecta set a near/far-side difference in megaregolith depth
  (Petro & Pieters 2008, *MAPS* 43 [2]). GRAIL gives a highland bulk density of 2 550 kg/m³, "a mean porosity of 12%"
  (Wieczorek et al. 2013 [2]).
  - **The law family exists**: cumulative ejecta from the crater record, which the game already holds (Neukum
    production, K9). A megaregolith depth per body could be computed from the charter's age and impact flux. This was
    not researched further.
- **Ejecta blankets**: thickness at range r from a crater of radius R, t = 0.14·R^0.74·(r/R)^−3.0 (McGetchin, Settle &
  Head 1973, *EPSL* 20). This is [2]: the form comes from the CTEM code's citation and a 2024 *PSJ* refit (0.14 R^0.77,
  decay exponent 2.8 ± 0.1). Pike 1974 argues that basin ejecta are thicker [2]. Ejecta are the only "cover" of an
  airless, lava-free body, and they are unbedded breccia.
- **Mare basalt (where a body has volcanism)**:
  - Layering is seen in crater walls: Dawes, Bessel, Dionysius. LROC/LOLA give mean flow thickness at Dawes of
    5.7 ± 4.7 to 18.1 ± 8.9 m, "most likely larger than true flow thicknesses" (Needham 2014, BSc thesis [S]).
    Apollo 15 photographs of Hadley Rille show "lava layers that were on the order of 1-10 m thick". Crater-statistics
    units give ~30–60 m (Head et al. 2002), cited there [S].
  - Hawaiian analogues show image-derived thicknesses overestimate by 1.2–3.5× (Needham [S]; USGS 2025 abstract [2]).
  - Total mare fill: ~400 m average in the western maria (De Hon 1979). The nearside mean is 0.74 km from GRAIL (Gong
    et al. 2016). The degradation-corrected median is 105 m, ranging 33–455 m [all 2].
- **Crater walls**: complex craters collapse into terraces [M]. They show layers only where the target is layered (mare
  flows). Highland walls show the regolith–megaregolith gradation, blocky and unbedded [2: the LROC wall-layering
  pages are all on maria].
- **For the home moon** (stagnant lid, Te 1 094 km, no volcanoes by K7): no beds. The bedrock (the body's one bedrock
  draw) is drawn as fractured, blocky breccia. Fracture density falls with depth over the megaregolith's 1.5–2.5 km.
  Ejecta blankets are breccia deposits that bury older ground; the outcrop rule applies to them only as material
  shares, not as beds.
- An impact-melt sheet on a complex crater's floor is a lawful flat layer (melt volume ∝ D^~3.85, Cintala & Grieve
  1998 [M]); it is optional.

---

## 8. Q7: Inputs, data and the point's rock

### 8.1 Each law: inputs and where they live

| Law | Inputs | Held on both hosts? | New per-node data |
|---|---|---|---|
| The base as a passive marker (§3, §5.1): starts at `z_start − C_pre`, moved by every uplift, subsidence and rebound increment, never by erosion or deposition; reset to the surface where rock is laid on exposed basement (a new unconformity) | the solve's uplift, rebound and deposit, per pass; `C_pre` | no (solve state) | **the base's height**: i16 whole metres from the ladder radius (as `z_m`), **+2 B a node = 17.7 MB a planet**, row 10 → 12 B, tile 40 960 → 49 152 B. Alternative: a signed log class of `B − z` in 1 B (8.87 MB), with ~1 m steps near zero and ~9 % steps deep (a 1 km cover's contact ±45 m) [A] |
| Thermal sag after each plate's raise | raise time (solve), β (named scatter), lithosphere thickness a (named: 125 / 200 km), ρm, α, T1, κ (named) | no | none beyond the base: it is in the solve |
| Rift and margin subsidence | β from the margin's necking, crust thickness | no | none beyond the base |
| Foredeep | belt load (solve), Te, g, ρ | no | none beyond the base |
| Isochron beds (optional, §5.1) | A(x), the depositional thickness | no | **+1 B a node** (8.87 MB): log class of A |
| Rift blocks | strike (boundary direction), block width ~ brittle thickness, θ from β and Coulomb | no (plates are a float draw; A5) | A5's strike (1 B) plus a distance-to-axis term, or ship the block field's phase. **Open.** |
| Province split (stable continent = cover + basement; continental rift; ridge; arc; flood basalt) | the land's own words | no | 0 B (A4: new codes; the recipe's province rows grow) |
| Basement mosaic (plutons, foliation) | seed + position (a hashed point process like B83's Poisson-disk points), per-plate strike draw | **yes** (seed) | none, if the strike is a seed draw per region |
| Ocean cover | crust age (ridge distance / spreading speed), latitude | no | rides the base field (B under the floor) |
| Megaregolith (airless) | the body's crater record (charter age, flux) | **yes** (charter) | none |

Every per-node field above is an **SL6 ask** (default NO). The base cannot be computed by a client: it is the integral
of the solve's uplift history.

### 8.2 The rock of a point (both hosts, integer recipe)

For a point at radius r over column direction d:

1. `B(d)` = the base's height interpolated from the node rows. The interpolant must be integer-exact on both hosts. It
   should be smoother than bilinear, so that the base's slope breaks do not print node lines onto steep outcrops [A].
2. If `r < B(d)`: **basement**. Rock = the basement law at d. On a body with a crust: granite inside a pluton of the
   seeded pluton field, otherwise gneiss with the region's foliation; gneiss is a new substance. On an airless body:
   the bedrock breccia. **No bed index.**
3. If `r ≥ B(d)`: **cover**. Bed index `k = ⌊(r − B(d))/s⌋`, with s the spacing today's `bed_of` already uses
   (`BEDS_PER_SPACING · sediment_m`, 138 m on the home planet). The cover rock is the province's cover list, hardness
   and pick hashed on k as today.
   - Isochron variant: `k = ⌊N·(r − B(d))/A(d)⌋`.
   - Rift blocks add the block's rigid rotation, so the beds dip θ toward the block's fault.
   - Flood-basalt cover uses the flow thickness (8–17 m), not s.
4. This **replaces the datum**: today `bed_of(datum, …)` counts from one radius per body (`terrace.rs`, `cell.rs`).
   The kernel then reads B per column, as it reads the province per column. The GPU shell writes the province as zero
   today and would need B the same way.
5. The fine solves' erodibility (B202) and the far shares (A8) read the same k and the same cover/basement test. The
   shard folds the far shares from the fine tiles.

---

## Recommended law set (bench first, in this order)

1. **THE BASE AS A MARKER (bench copy of the macro solve).** Track `B` per node. It starts at `z_start − C_pre` and moves
   with every uplift, subsidence and rebound step, never with erosion or deposition. Where rock is laid on exposed
   basement, B resets to the surface there.
   - Run twice: `C_pre = 0` (law only), and `C_pre` = a named Earth calibration (Q1).
   - Readings: the land share with basement exposed against GLiM (64 % sediments, 20 % plutonic + metamorphic, 6 %
     volcanic, 10 % water or ice) and Ronov (~80 % covered), never targets; cover thickness by province against
     §2.2–2.5.
   - Pictures on three stands (a shield edge, a canyon in a plateau, a basin rim) at 128 m and 16 m, from the side.
2. **THE SUBSIDENCE LAWS** in the same bench copy, one at a time:
   - thermal sag after each plate's raise (McKenzie / Sleep; τ = a²/π²κ; β a named history scatter 1.05–1.5;
     a 125 / 200 km named);
   - rift and margin subsidence with the margin's own necking β;
   - the belts' load on the foreland by the game's Te (Garfunkel & Greiling closed forms);
   - then the law for laying the to-sea rock on shelves (research owed).
   - The gate: B39/B47's convergence tolerance, the sediment kept exactly (B54/B56).
3. **TILT AND OUTCROP PICTURES**: the bed index from B (parallel first; the isochron variant only if it reads better),
   with B202's per-point erodibility, so cuestas, mesas, inliers and outliers come out of the 16 m solve itself.
4. **THE BASEMENT'S LOOK**: a gneiss substance (a scan pick or buy), the seeded pluton field (granite), a foliation
   strike per region (seed identity), and sheet joints by Martel's criterion. Pictures of a shield hillside against
   the relief-class readings.
5. **THE PROVINCE SPLIT (A4)**: stable continent (cover + basement); continental rift (dominoes: Coulomb φ0 by
   Byerlee, θ from β, lock-up at 30°, width ~ brittle thickness named); flood basalt (8–17 m flows, Pe-law columns as
   texture); ridge; arc.
6. **AIRLESS BODIES**: no beds; regolith over breccia megaregolith; ejecta by McGetchin; layered walls only in
   lava-filled basins.

**Named calibrations this set needs** (each with its source):
- `C_pre` (if not zero): platform ~1 km (Sloss via Allen & Armitage), or a CRUST1.0 reading by crust type.
- Cratonic β 1.05–1.5 (Allen & Armitage 2012).
- Lithosphere thermal thickness 125 / 200 km, and McKenzie's ρm, α, T1, κ (Angevine 1990).
- Sediment density 2 300–2 500 kg/m³.
- Pelagic √age law (Straume et al. 2019; biology-dependent).
- Pluton spacing and size (Rickard; Cruden & McCaffrey).
- Rift block width over brittle thickness (Soliva et al. 2006; Vendeville et al. 1987).
- Brittle thickness.
- Flow thickness 8–17 m (Self et al. 2021).
- Column Pe ~0.3 (Goehring 2013).

---

## Open questions for the owner

1. **The inherited cover (`C_pre`).** No law gives the cover a plate carried before its last raise.
   - (a) Zero: all cover is built by the solve's own laws since each raise. This is lawful, but the old plates' land may
     read mostly basement until law 2 is built.
   - (b) A named Earth calibration: which reading? Sloss's ~1 km platform, or CRUST1.0's continental sediment by crust
     type.
2. **SL6: the base's height per node.** 2 B (i16 metres, 17.7 MB a planet; row 10 → 12 B), or 1 B (a signed log class
   of base minus ground, 8.87 MB, coarser deep down)? It replaces A6 ("the cover's thickness, a log class") with a
   signed form that also places the base above the ground where the cover is gone.
3. **Beds**: parallel to the base at the body's bed thickness, or isochron beds thickening into basins (+1 B a node)?
4. **The province split (A4)** and a **gneiss** (and schist) substance. Today "CrystallineBasement" names all stable dry
   continent and beds it with slate, marble, granite and quartzite. Under the outcrop rule it becomes cover over
   basement, with a platform cover list (sandstone, shale, limestone) and an unbedded basement.
5. **The rock that reaches the sea**: lay it on shelves and forelands by a law (a generator change; research owed)?
   Today it vanishes into a sum.
6. **Basement identity draws**: may the foliation strike be a per-region seed identity (history, T9)? May the pluton
   spacing and size be named Earth calibrations?
7. **The moon**: confirm no beds, blocky breccia megaregolith, and layered walls only in lava-filled basins (none on the
   home moon).
8. **Order**: should the marker (1) and the subsidence laws (2) join the next generator change with the queued items,
   as one world move?

---

## Sources

**Read at source [S]**
- Allen, P.A. & Armitage, J.J. (2012). Cratonic basins. In Busby, C. & Azor, A. (eds), *Tectonics of Sedimentary
  Basins: Recent Advances*, Wiley-Blackwell, ch. 30, 602–620. doi:10.1002/9781444347166.ch30.
- Angevine, C.L., Heller, P.L. & Paola, C. (1990). *Quantitative Sedimentary Basin Modeling*, AAPG Continuing Education
  Course Notes 32, ch. 4 "Thermal subsidence" (the equations' images are absent from the text layer; eq. 4.11 was
  legible).
- Chamberlin, R.M. (1983). Cenozoic domino-style crustal extension in the Lemitar Mountains, New Mexico — a summary.
  NMGS 34th Field Conference Guidebook, 111–118. doi:10.56577/FFC-34.111.
- Garfunkel, Z. & Greiling, R.O. (2002). The implications of foreland basins for the causative tectonic loads. EGU
  Stephan Mueller Spec. Publ. Ser. 1, 3–16. doi:10.5194/smsps-1-3-2002.
- Goehring, L. (2013). Evolving fracture patterns: columnar joints, mud cracks and polygonal terrain. *Phil. Trans. R.
  Soc. A* 371, 20120353 (arXiv:1211.6762v2). doi:10.1098/rsta.2012.0353.
- Green, P.F., Lidmar-Bergström, K., Japsen, P., Bonow, J.M. & Chalmers, J.A. (2013). Stratigraphic landscape analysis,
  thermochronology and the episodic development of elevated, passive continental margins. *GEUS Bulletin* 30, 150 pp.
- Keller, C.B., Husson, J.M., Mitchell, R.N. et al. (2019). Neoproterozoic glacial origin of the Great Unconformity.
  *PNAS* 116(4), 1136–1145. doi:10.1073/pnas.1804350116.
- Leeder, M.R. & Gawthorpe, R.L. (1987). Sedimentary models for extensional tilt-block/half-graben basins. *Geol. Soc.
  Spec. Publ.* 28, 139–152. doi:10.1144/GSL.SP.1987.028.01.11.
- National Park Service, Grand Canyon NP. *Life & Geology* (visitor brochure, PDF).
- Needham, H. (2014). *Investigation of layered lunar mare lava flows through LROC imagery and terrestrial analogs*.
  BSc thesis, University of Hawaiʻi.
- Royden, L., Sclater, J.G. & Von Herzen, R.P. (1980). Continental margin subsidence and heat flow. *AAPG Bulletin*
  64(2), 173–187 (an OCR copy).
- Self, S., Mittal, T. & Jay, A.E. (2021). Thickness characteristics of pāhoehoe lavas in the Deccan Province … and in
  continental flood basalt provinces elsewhere. *Front. Earth Sci.* 8. doi:10.3389/feart.2020.630604 (the first
  100 000 characters, through the fetch tool).
- Straume, E.O., Gaina, C., Medvedev, S. et al. (2019). GlobSed: updated total sediment thickness in the world's
  oceans. *G³* 20, 1756–1772. doi:10.1029/2018GC008115 (accepted manuscript).
- Weed, E.G.A., Minard, J.P., Perry, W.J. Jr., Rhodehamel, E.C. & Robbins, E.I. (1974). Generalized pre-Pleistocene
  geologic map of the northern United States Atlantic continental margin. USGS Map I-861 (text).
- Xie, X. & Heller, P.L. (2009). Plate tectonics and basin subsidence history. *GSA Bulletin* 121, 55–64.
  doi:10.1130/B26398.1.

**Secondary or abstract [2]**
- Armitage, J.J. & Allen, P.A. (2010). *J. Geol. Soc.* 167, 61–70. doi:10.1144/0016-76492009-108.
- Cruden, A.R. & McCaffrey, K.J.W. (2001). *Phys. Chem. Earth A* 26, 303–315.
- DeCelles, P.G. & Giles, K.A. (1996). *Basin Research* 8, 105–123.
- Dürr, H.H., Meybeck, M. & Dürr, S.H. (2005), the continental lithology map (EarthRef record).
- Ebinger, C.J., Jackson, J.A., Foster, A.N. & Hayward, N.J. (1999). *Phil. Trans. R. Soc. A* 357, 741–765.
  doi:10.1098/rsta.1999.0351.
- England, P. & Molnar, P. (1990). *Geology* 18, 1173–1177.
- Goehring, L., Mahadevan, L. & Morris, S.W. (2009). *PNAS* 106, 387–392. doi:10.1073/pnas.0805132106 (bot wall).
- Gong et al. (2016), De Hon (1979), Du et al. (2019): mare thickness abstracts.
- Hartmann, J. & Moosdorf, N. (2012). *G³* 13, Q12004. doi:10.1029/2012GC004370 (PANGAEA abstract).
- Hartmann, W.K. (1973). *Icarus* 18, 634–636.
- Jackson, J.A. & McKenzie, D. (1983). *J. Struct. Geol.* 5, 471–482 (via Leeder & Gawthorpe).
- Jahns, R.H. (1943). *J. Geol.* 51, 71–98 (record); Dale's quarry observations (quarry-history site).
- Laske, G. & Masters, G. (1997). *EOS* 78, F483; CRUST1.0 (Laske et al. 2013) (IGPP pages).
- Martel, S.J. (2017). *J. Struct. Geol.* 94, 68–86. doi:10.1016/j.jsg.2016.11.003 (abstract).
- McCaffrey, K.J.W. & Petford, N. (1997). *J. Geol. Soc.* 154, 1–4.
- McGetchin, T.R., Settle, M. & Head, J.W. (1973). *EPSL* 20, 226–236 (via a 2024 *PSJ* refit and the CTEM code);
  Pike (1974) comment.
- McKenzie, D. (1978). *EPSL* 40, 25–32. doi:10.1016/0012-821X(78)90071-7 (via Angevine 1990 and Royden 1980; login
  wall).
- Mitrovica, J.X., Beaumont, C. & Jarvis, G.T. (1989). *Tectonics* 8, 1079–1094. doi:10.1029/TC008i005p01079.
- Petro, N.E. & Pieters, C.M. (2008). *MAPS* 43; Thompson, T.W. et al. (2009). *Geology* 37.
- Rickard (Archean pluton arrays, abstract); Loucks (EGU26-15236, abstract).
- SERC *Visible Geology* "Rule of V's"; U. Oregon outcrop-pattern pages.
- Sleep, N.H. (1971). *Geophys. J. R. astr. Soc.* 24, 325–350.
- Soliva, R., Benedicto, A. & Maerten, L. (2006). *J. Geophys. Res.* 111, B01402.
- Steckler, M.S. & Watts, A.B. (1978). *EPSL* 41, 1–13.
- Thurston, P.C. (2015). *Geoscience Canada* 42, 437–484 (abstract).
- Van Kranendonk, M.J. et al. (2004). *Precambrian Res.* 131, 173–211.
- Weissel, J.K. & Karner, G.D. (1989). *J. Geophys. Res.* 94(B10), 13919–13950.
- Wieczorek, M.A. et al. (2013). *Science* 339, 671–675.

**From memory [M], to verify before use**
- Anderson (1951), the faulting dip rule.
- Cintala & Grieve (1998), impact melt volume.
- Erslev (1991), trishear.
- Kenyon & Turcotte (1985), prograding-delta diffusion (*GSA Bull.* 96, 1457–1465).
- Steno's original horizontality.
- Thompson (1960) and Wernicke & Burchfiel (1982), the domino relation.
- The trap-topography mechanism.
