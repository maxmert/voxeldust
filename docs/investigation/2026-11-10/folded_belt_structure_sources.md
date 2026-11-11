# The folded belts' structure: the laws and their numbers (ruling B222)

Read-only literature study, 2026-11-10. It asks which published laws give a collision belt's tilted, folded and
thrust beds, and with which numbers. It does not repeat `2026-11-06/bed_thickness_sources.md`,
`2026-11-06/layered_cliff_sources.md` or `2026-11-07/rock_mass_strength_sources.md`.

**What the game holds, as read for this study.**
- The beds: one thickness a body (`StrataTable::sediment_m`; 69 m on the home planet), two beds a cycle (138 m), counted
  from a fixed radius. Each bed's rock comes from its node's province. FoldedBelt has four rocks: shale and slate
  (soft), granite and quartzite (hard).
- The node row carries height, water, discharge, climate bytes and the province byte. It carries no strike, dip,
  uplift, shortening, exhumation or cover thickness.
- The macro solve's belt law knows a critical wedge for each belt node. Each node has its distance to the boundary
  (`WedgeNode::dist_m`), its side (pro, retro or Andean), its influx, its window and its ceiling
  (`crates/terrain/src/belts.rs`). The wedge's taper uses Taiwan's frictions: `μ = 1.03` (φ = 45.8°) and
  `λ = λ_b = 0.7`. All of this is working state and is thrown away.
- The ground step design names two things for later. K3 law 5: the bed index reads `r − U_s(site)` (about 1.9° of tilt
  on a belt's flank), and folds follow Biot's wavelength for the competent stack. Data row A5 is the strike/dip ask.

**Marks.**
- **[S]**: read at source (the full text, or the page named).
- **[2]**: secondary. Either an abstract or search-index text, or another paper's restatement; the restating paper is
  named.
- **[A]**: my arithmetic. It was done in the scratchpad only, not in the repo.

**Access.** Full texts read:
- Schmalholz & Mancktelow 2016 (open access).
- Alavi 2007, Sherwin & Chapple 1968 and Suppe 1983 (American Journal of Science, now open). Sherwin & Chapple and
  Suppe are image scans, so only their first pages were read.
- Sak et al. 2012 (the author's PDF).
- Ruh, Kaus & Burg 2012; Collignon et al. 2014 and 2015; Fernández & Kaus 2014 (the Mainz group's PDFs).
- Affolter & Gratier 2004 (ISTerre).
- Engelder & Marshak 1985 (the author's scan, pages 327, 335 and 337 read).
- The EGU abstracts of Yamato et al. 2010 and Mouthereau & Yamato 2011.

Behind walls from this machine:
- GSA/GeoScienceWorld: Biot 1961, Currie et al. 1962, Ramsay 1974, Yamato et al. 2011, Grasemann & Schmalholz 2012.
- Wiley/AGU: Mouthereau et al. 2007, Sherkati et al. 2006.
- Elsevier: Hudleston & Treagus 2010, Ito & Moore 2021.
- HAL (an Anubis bot check), Hawaii ScholarSpace (a bot check), figshare (403), opentextbc (403).

---

## 1. Fold wavelength

### 1.1 One competent layer (Biot 1957/1961; Ramberg 1961–64)

- **The law.** A viscous layer of thickness H in a weaker viscous matrix, with viscosity ratio R = η_layer/η_matrix,
  amplifies every wavelength. One wavelength grows fastest (Schmalholz & Mancktelow 2016, Eqs 12–14 [S]):
  `L_d = 2πH (R/6)^{1/3}`. Its growth rate relative to the bulk shortening rate is `α_d = (4R/3)^{2/3}`. The form was
  first derived by Biot (1957) [S in the review]. Sherwin & Chapple 1968 state it as their Eq. 1 [S].
- **Power-law rock.** For layer exponent n and matrix exponent n_M:
  `L_d/H = 2π (R/6 · n_M^{1/2}/n)^{1/3}` and `α_d = 1.21 (n·n_M)^{1/3} R^{2/3}` (Table 2 [S]).
- **When folding is visible.** Folding is significant when α_d > 10, that is A/A₀ > 10 within 20 % shortening. This
  needs R ≳ 25 for linear viscous rock, or an effective R ≳ 8 for n = n_M = 3 (Schmalholz & Mancktelow 2016, §2.1.1 [S]).
- **Natural ratios.**
  - Sherwin & Chapple 1968 [S, abstract and p. 167] measured 818 small single-layer folds, mostly quartz veins in slate
    and phyllite. The mean relative wavelengths L/h were **4.0–6.8**. Read with Biot's formula, these give R = **2–8**,
    too low for the theory to apply.
  - Correcting for the layer's uniform shortening and thickening during folding gives R = **14–30**. The same
    correction gives uniform shortening and thickening of **1:2.7 to 1:5.7**.
  - Schmalholz & Mancktelow 2016 [S], citing Hudleston & Treagus 2010 [2]: common natural L/H lies between **2 and 16**,
    with a mean of about **6.5**.
  - Currie, Patnode & Trump 1962 [2, a search-index abstract]: in sedimentary strata, fold wavelength is about
    **27 times the thickness of the dominant (competent) member**. [A] Through Biot's formula that equals R ≈ 476.
- **Why natural ratios run low.** Folds keep shortening after they are selected, so the wavelength "locks" at a
  shorter, preferred value (Sherwin & Chapple 1968; Fletcher 1974; Johnson & Fletcher 1994, all restated in
  Schmalholz & Mancktelow 2016 [S]). The wavenumber grows as `ds/dt = −2·D̄_xx·s`.
- **[A] on the game's bed (h = 69 m).**

  | R | λ |
  |---|---|
  | 10 | 0.51 km |
  | 25 | 0.70 km |
  | 100 | 1.11 km |
  | 476 (Currie's 27 h) | 1.86 km |

  None of these is a belt-scale fold; they are the scale of the second-order (parasitic) folds.

### 1.2 Many layers

- **Biot's confined multilayer** (internal buckling; Biot 1964a, restated in Schmalholz & Mancktelow 2016, Eq. 32
  [S]): `L_d = 1.9·√(H·H_tot)`.
  - Competent and incompetent layers of equal thickness H, total stack thickness H_tot, and R > 50.
  - "The dominant wavelength is independent of (or extremely insensitive to) the viscosity ratio."
  - The general form (Eq. 33) is `L_d = 1.9 (1 + 3.63·(η/η_M)·a³·m)^{1/6}·√(H·H_tot)`, with a = H_M/(H_M + H).
  - It assumes the stack's top and bottom stay straight. A cover under a free surface does not meet that.
  - [A] With h = 69 m: H_tot = 2 km gives 0.71 km; 7 km gives 1.32 km; 10 km gives 1.58 km.
- **Embedded multilayer, m competent layers** (Schmid & Podladchikov 2006, restated in Schmalholz & Mancktelow 2016
  §2.1.2 [S]). The mode depends on the spacing H_m between competent layers:

  | Condition | Mode | L_dm |
  |---|---|---|
  | H_m/H < H/L_d | effective single layer | m·L_d |
  | H/L_d < H_m/H < L_d/H | true multilayer | m^{1/3}·L_d |
  | H_m > L_d | real single layers | L_d |

  - The true multilayer's growth rate is about m^{2/3}·α_d, up to about 0.83 R^{1/3}·α_d.
  - Folds spaced farther apart than about one wavelength do not interact: the folding is disharmonic (Ramberg's
    contact strain [S, restated]).
  - [A] The game's uniform alternation has H_m = H = 69 m, so it sits in the true-multilayer mode for any R > 1.

  [A] Its wavelength for m = H_cover/138 competent beds:

  | R | 2 km cover | 7 km cover |
  |---|---|---|
  | 14 | 1.40 km | 2.13 km |
  | 30 | 1.81 km | 2.74 km |
  | 100 | 2.70 km | 4.10 km |
  | 476 | 4.54 km | 6.90 km |

### 1.3 Gravity and the détachement (the belt-scale law)

- **Biot 1961.** A viscous layer floating on an inviscid medium under gravity (Schmalholz & Mancktelow 2016, Eq. 34
  [S]): `L_d = 2πH·√(2η|D̄_xx| / (Δρ·g·H)) = 2πH/√Ar_F`.
  - Ar_F is the Argand number for folding (Schmalholz, Podladchikov & Burg 2002).
  - Δρ is the density difference between the material below the layer and above it.
  - `4η|D̄_xx|` is the layer-parallel differential stress σ_d.
  - Ramberg & Stephansson (1964) checked the law in the laboratory: L_d/H ∝ √(σ/ΔρgH) [S, restated].
  - The wavelength is the same for a power-law layer.
  - The growth rate is `α_d = 6n·2η|D̄_xx|/(ΔρgH)` (Schmalholz et al. 2002, Eq. 35 [S, restated]).
  - Biot judged folding significant only when `4η|D̄_xx|/(ΔρgH) ≳ 9`.
- **Détachement folding.** A power-law layer of thickness H on a linear viscous layer of finite thickness H_M (Table 2
  [S]; the table names no source, most likely Schmalholz et al. 2002): `L_d/H = 1.2π (R/3n)^{1/6} (H_M/H)^{1/2}`.
  - [A] H_M/H = 0.1–0.25 with R = 100–1 000 gives L_d/H = 1.8–5.0.
- **Multilayer détachement folding** (Fernández & Kaus 2014 [S], a 7-page chapter).
  - Three viscosities: salt, weak layers and competent layers. Seven folding modes, each with its own scaling law. The
    non-dimensional parameters are R₁ = η_c/η_s, R₂ = η_c/η_w, H_s/H_o and `Ar = Δρ g H_o/(2η_c ė)`.
  - For Earth-like R₁ < 10⁵, gravity matters, "and as a consequence … the deformation rate … has an effect on the
    dominant wavelength".
  - In 3-D the selected wavelength holds after 30 % shortening, normally distributed about the dominant one.
- **Folding or faulting.** Ruh, Kaus & Burg 2012 [S]:
  - One frictional basal détachement under a brittle cover makes thrusts, not folds.
  - Several weak layers make folds. A salt détachement of 10¹⁸ Pa·s makes isolated box folds. Several salt layers make
    long-wavelength folding.
  - Two wavelengths form together: a short one set by the depth of the upper détachement, and a broad one set by the
    depth of the basal détachement.
- **The Zagros.** Yamato, Kaus, Mouthereau & Castelltort 2011 [2, the UNIGE abstract]:
  - A single basal détachement under a brittle cover gives thrusting, which does not match the Zagros.
  - Adding the weak layers documented in the field gives "crustal-scale folding … with the correct spacing and time
    scales".
  - "Fold spacing can be used to constrain the friction angle of the crust, which is similar to 5 degrees in the Zagros
    fold belt." The upper crust is weak on geological time, possibly because of fluids.
  - Yamato et al. 2010 [S, EGU abstract]: one viscous layer cannot fit both the Zagros wavelength and its growth rate.

**[A] The gravity law against the Zagros, with its measured stress.** The calcite twins in the Fars folds give a peak
differential stress of **40 ± 15 MPa** (Mouthereau & Yamato 2011 [S, EGU abstract]). The Fars stratigraphic cover is
about **7 km** (Alavi 2007 [S]). Take Δρ = 2 200 kg/m³ (Hormuz salt below, air above) and g = 9.81:

| σ_d | Cover | λ/H | λ |
|---|---|---|---|
| 40 MPa | 7 km | 2.29 | 16.0 km |
| 25 MPa | 7 km | 1.81 | 12.7 km |
| 55 MPa | 7 km | 2.68 | 18.8 km |
| 40 MPa (Δρ = 2 550, rock over air) | 7 km | 2.12 | 14.9 km |

The measured Fars wavelength is 15.8 ± 5.3 km. **The law reproduces it with the measured stress and no tuning.**

The growth rate is the catch. `σ/(2ΔρgH)` = 0.132, so α_d = 0.8·n. Reaching α_d > 10 needs n ≳ 13: the cover must
behave as a frictional-plastic, near-rigid-plastic rock, not a linear viscous one. That agrees with Yamato's
frictional models.

**[A] The same law with the stress the game's own wedge implies.**
- A critical Coulomb wedge stands at failure everywhere (Davis, Suppe & Dahlen 1983, as the game uses it). With σ₁
  horizontal and σ₃ = ρgz, the effective differential stress is `(σ₁ − σ₃) = (1 − λ)·[2 sin φ/(1 − sin φ)]·ρgz`.
- The mean over a cover of thickness H is half of that coefficient times ρgH. Gravity and H both cancel:
  `λ/H = 2π·√(k·ρ/(4Δρ))`, with k the coefficient above.

| Frictions | k | λ/H |
|---|---|---|
| Taiwan's (the game's): μ = 1.03, λ = 0.7 | 1.52 | 3.9–4.2 |
| φ = 30°, λ = 0.7 | 0.60 | 2.4–2.6 |
| φ = 5°, dry (Yamato's Zagros) | 0.19 | 1.4–1.5 |

### 1.4 The measured belts

| Belt | Fold wavelength | The controlling thickness | λ/H [A] | Source |
|---|---|---|---|---|
| Zagros, Fars Simply Folded Belt | 15.8 ± 5.3 km; "~16 km"; 14.5 km | cover 7–12 km; 7 km stratigraphic in Fars, 9 km in the Dezful; up to 15 km where thickened; Hormuz salt 0.5 to > 2 km | 1.5–3.0 at 7 km; 1.1–2.1 at 10 km | Mouthereau et al. 2007 [2, restated by Mouthereau & Yamato 2011 [S abstract] and Collignon et al. 2014 [S]]; Ruh et al. 2012 [S]; Alavi 2007 [S] |
| Pennsylvania Valley and Ridge | first-order folds **7–12 km**; second-order détachement folds **1–3 km** above the Reedsville roof thrust | basal détachement in the Cambrian Waynesboro shale, **7.2 km** deep at the front to **10.6 km** at the southern margin (dipping 3°) | 0.7–1.7 | Sak et al. 2012 [S] |
| Appalachian Plateau | **10 km**, 100 m amplitude, limbs < 2° (Wedel 1932) | the Salina salt (depth not read) | — | Sak et al. 2012 [S] |
| Jura | not found at source | cover 0.8–2 km; Triassic evaporites < 500 m initially | — | Ruh et al. 2012 [S] after Sommaruga 1997; Affolter & Gratier 2004 [S] |
| Parry Islands fold belt | (upright anticlines, broad synclines) | evaporites 60–2 200 m; an upper shale up to 950 m | — | Ruh et al. 2012 [S] |

- Ruh et al. 2012 [S] and Alavi 2007 [S] describe the Zagros folds as periodic, mostly symmetrical and open. Alavi
  describes them as asymmetric toward the foreland, in the NE tight to overturned.
- The Valley and Ridge folds are FORCED folds over duplex horses (fault-bend folding). Their spacing follows the horses,
  not buckling (Sak et al. 2012 [S]).
- Colman-Sadd 1978 (*AAPG Bull.* 62, 984–1003) ties the Zagros wavelengths to the Competent Group. It is cited by Alavi
  and Collignon; not read.
- Sherkati et al. 2006 [2, search text]: in the central Zagros, folds above an intermediate détachement are shorter and
  their wavelength is "controlled by the thickness of the sedimentary cover".

### 1.5 What sets the wavelength, and what the game could compute

- **Belt-scale folds (5–30 km).** The whole cover above the active détachement sets them: its thickness H_dec, its
  mechanical layering, and its stress state. The ratio λ/H_dec runs about 1–3 on Earth's belts [A, the table above].
  The gravity law gives the ratio from the stress.
- **Second-order folds (0.5–7 km).** These are the competent beds as a multilayer (§1.2): the game's own bed
  thickness, with R as a named calibration.
- **The game holds** h (the bed thickness) and g.
- **The game could compute, in the macro solve,** the cover's thickness, which is the détachement depth (the deposit and
  the subsidence; this is A6's ask). It could also compute the cover's stress state from the critical wedge it already
  solves.
- **Nothing the game holds** says whether a cover has a salt détachement or a frictional one. That is the difference
  between λ/H ≈ 2 (the Zagros, measured stress) and ≈ 4 (Taiwan's frictions).

---

## 2. Fold shape, amplitude and the belt's shortening

### 2.1 Geometry against shortening [A]

These hold for a line of constant length (flexural slip, parallel folds), where e is the fold's own shortening:

| Profile | Rule |
|---|---|
| Chevron (straight limbs, sharp hinges) | `e = 1 − cos θ`, θ the limb dip |
| Sinusoid | max dip = atan(2πA/λ); e from the arc length |
| Kink and box folds | chevron limbs with flat crests and troughs: the same e for the limb dip, over the limbs' share of the wavelength |

| Limb dip | Chevron e | Sinusoid e | Sinusoid A/λ |
|---|---|---|---|
| 5° | 0.4 % | 0.2 % | 0.014 |
| 10° | 1.5 % | 0.8 % | 0.028 |
| 20° | 6.0 % | 3.1 % | 0.058 |
| 30° | 13.4 % | 7.3 % | 0.092 |
| 45° | 29.3 % | — | — |
| 60° | 50 % | 35 % | 0.276 |
| 90° | 100 % | — | — |

- **When the exponential solution breaks down** (Schmalholz & Podladchikov 2000; Schmalholz & Mancktelow 2016, Eq. 30
  [S]): at `A/L = 1/(π√(2α_d))`. For linear viscous folds that is a limb dip of about 24° at R = 25 and 15° at R = 100.
  Beyond it the folds grow by the finite-amplitude solution (Eq. 29), which links A/L to L₀/L.
- **Limb straightening** (Schmalholz & Mancktelow 2016 [S], after Cobbold et al. 1971). Chevron folds form when conjugate
  kink bands converge, or as limbs straighten while sinusoidal folds amplify. Strong anisotropy gives kinks; weak
  anisotropy gives sinusoids.
- **The three end forms** (Johnson & Pfaff 1989 [S, restated]): parallel folds in a stack confined by soft rock,
  constrained folds by strong rock, and similar (chevron) folds when wavelengths are short against the stack.
- **Lock-up.** Chevron folds lock near a 60° interlimb angle, after which the whole stack shortens by pure shear
  (Ramsay 1974 [2, restated by Wikipedia "Chevron (geology)"; the paper behind GSA's wall]). [A] A symmetric 60°
  interlimb angle is a 60° limb dip, e = 50 %.
- **Tightness classes** (Davis et al. 2011, as restated by Waldron & Snyder's open textbook [2]):

  | Class | Interlimb angle |
  |---|---|
  | gentle | 180–170° |
  | open | 170–90° |
  | tight | 90–10° |
  | isoclinal | 10–0° |

  Chevron folds have interlimb angles of about 60°.

### 2.2 The belt's bulk shortening

| Belt | Bulk shortening | Source |
|---|---|---|
| Zagros, six balanced sections | **16.1–30.2 %** (minimum), 43–94 km | Alavi 2007 Table 1 [S] |
| Pennsylvania Valley and Ridge | **22 %** (77 km) | Sak et al. 2012 [S] |
| ↳ Valley and Ridge layer-parallel shortening | 20 % | Sak et al. 2012 [S] |
| ↳ Appalachian Plateau layer-parallel shortening | 13 % | Sak et al. 2012 [S] |
| ↳ Martinsburg slate (pressure-solution cleavage) | ≥ 50 % | Sak et al. 2012 [S] |
| Jura (trailing part) | Δl/l = **0.17–0.24**; displacement 9–28 km | Affolter & Gratier 2004 [S] |
| Parry Islands | < 11 % over a belt about 200 km wide | Ruh et al. 2012 [S] |
| Southern Canadian Rockies foreland belt | about 200 km maximum | Price 1981 [2, search text]; McConnell thrust about 35 km of slip (Price & Mountjoy 1970 [2]) |

- **Models.** In the 3-D détachement-folding models, folding starts after about 15 % shortening (Collignon et al. 2014
  [S]).
- **The rate.** At 0.2 shortening over 15 → 6 Ma, the Jura's natural strain rate is close to 10⁻¹⁵ s⁻¹ (Affolter &
  Gratier 2004 [S]).

**A law for the shortening [A].** No paper read states it in this form. It is plane-strain area conservation applied to
quantities the macro solve already holds.
- **Whole-crust (thick-skinned) shortening:** `e = ΔT/(T₀ + ΔT)`, where ΔT is the crust's thickening. Under Airy
  isostasy without erosion, `ΔT = z_regional·ρ_m/(ρ_m − ρ_c)`. With the game's ρ_m = 3 300 and ρ_c = 2 800 kg/m³ and
  T₀ = 35 km:

  | Regional height | e |
  |---|---|
  | 0.3 km | 5 % |
  | 1.0 km | 16 % |
  | 1.5 km | 22 % |
  | 3 km | 36 % |

  Erosion makes the true thickening larger, so a regional height gives a lower bound.
- **The thin-skinned cover in a wedge:** `e(x) = 1 − h_in/H(x)`. The incoming cover thickness h_in is thickened to the
  wedge's thickness H(x), so shortening rises from zero at the toe toward the hinterland.
- **From the solve's own sums:** `e = A/(A + W·T₀)`, where A is the area of crust the belt took in (the influx summed
  over the window) and W is the belt's width.
- **The split.** The total stretch splits into layer-parallel shortening, folding and thrusting:
  `(1 − e) = (1 − e_LPS)(1 − e_fold)(1 − e_thrust)`. Only e_LPS has a measured Earth value here (13–20 %, Sak et al.
  2012). No law in the papers read gives the split.

### 2.3 Vergence and asymmetry

- **The Zagros.** The anticlines are "typically asymmetric, overturned, SW-verging", toward the foreland. They are
  parallel style, by flexural slip. Fault-propagation and fault-bend folds dominate (Alavi 2007 [S]).
  - In the field they are "predominantly angular in the core and only nearly-rounded … in the outer arc".
  - The thrusts are NE-dipping and SW-verging. They are low-angle near the front, and older and high-angle (back-rotated)
    in the inner highlands [S].
  - Costa & Vendeville 2002 [2, restated by Alavi]: folds verge toward the foreland when the backstop deforms.
- **The Valley and Ridge.** The folds are asymmetric, with steeper northern (foreland) limbs (Rodgers 1949, restated by
  Sak et al. 2012 [S]).
- **Simple shear alone gives roughly symmetric folds** (Schmalholz & Mancktelow 2016 §5 [S]; Viola & Mancktelow 2005;
  Llorens et al. 2013). The foreland asymmetry is therefore the fault-related folds' geometry, not the buckling's.
- **Fault-bend folding** (Suppe 1983 [S, abstract and p. 684]): beds bend as they ride over bends in a fault; the fold
  shape follows from the fault shape for sharp bends. [A] Beds riding up a ramp from a flat take the ramp's dip, so the
  backlimb dips at the ramp angle.
- Fault-propagation folds, with steep or overturned forelimbs (Suppe & Medwedeff 1990), were not read; no numbers are
  given here.

### 2.4 Dips from the foreland to the internal zone

In the Zagros the folds tighten from the deformation front to the NE (Alavi 2007 [S]). [A] gives the symmetric limb dip
and the chevron e:

| Position | Interlimb angle | Limb dip | Chevron e |
|---|---|---|---|
| Deformation front (late Pliocene–Recent) | about 170° | 5° | 0.4 % |
| Middle, younger and more open | 110–140° | 20–35° | 6–18 % |
| NE, older, closed or tight, locally isoclinal | 0–70° | 55–90° | 43–100 % |

- **The Appalachian Plateau, the gentlest end:** limbs under 2° (Sak et al. 2012 [S]).
- **The wedge's own tilt.** The game's K3 law 5 gives about 1.9° of tilt on a belt's flank, and the wedge's pro taper is
  2.17°. That is the regional tilt the folds ride on; it is not their limbs.

---

## 3. Fold axes, length and arrangement

### 3.1 Axes parallel to the belt

- **The Zagros.** The NW–SE anticlines follow the belt's trend (Alavi 2007 [S]). Arabia converges with Iran at about 60°
  to the boundary, and the convergence splits into two parts:

  | Part of the convergence | Rate | Carried by |
  |---|---|---|
  | Parallel to the trend | ~0.3 cm/yr | right-lateral strike-slip faults (the Main Recent Fault, Kazerun) |
  | Normal to the trend | ~0.65 cm/yr | "the dominant Zagros contractional folds and thrusts" |

  Vernant et al. 2004 [2, restated by Alavi].
- **[A] For the game:** fold axes follow the plate boundary's strike, perpendicular to the boundary-normal shortening.
  They do not follow the perpendicular to the convergence vector.
- Ghosh 1966 (restated in Schmalholz & Mancktelow 2016 [S]): under simple shear the fold axis grows parallel to the
  strain ellipse's major axis on the layer.

### 3.2 Length: periclines and aspect ratio

| Belt | Axial length and aspect ratio | Source |
|---|---|---|
| Zagros | up to about 150–200 km, en échelon "whale-back" anticlines; axial length to half wavelength typically > 10 ("forced folds") | Alavi 2007 [S] |
| Fars | axial lengths up to 100 km at about 16 km wavelength; relief about 1 000 m | Mouthereau & Yamato 2011 [S abstract], after Mouthereau et al. 2007 |
| Valley and Ridge | hinges 50–60 km at λ 7–12 km; aspect ratio 10:1–16:1 | Sak et al. 2012 [S] |
| Buckle folds, the norm | aspect ratio 5:1–10:1 | Sattarzadeh, Cosgrove & Vita-Finzi 2000 [2, restated by Sak] |

- Sak et al. read the Valley and Ridge's longer ratio as a sign of forced folds over fault-bend horses.
- **Models.** 3-D détachement folding selects no wavelength along the axis (Fernández & Kaus 2014 [S]). The aspect
  ratios therefore spread widely, "from elongated and sinuously perturbed to nearly egg-shaped".
  - Long Fars-type trains form when embryonic segments grow sideways and link (Collignon et al. 2014 [S]; Ramsey et al.
    2008 [2]).
  - A cover whose thickness varies in one or two directions gives "linear, large aspect ratio folds" (Collignon et al.
    2014 [S]).
- **[A] Plunge at a fold's closure** for a sinusoid with λ = 15 km:

  | Limb dip | Aspect ratio | Plunge |
  |---|---|---|
  | 10° | 5 | ≈ 2.6° |
  | 10° | 10 | ≈ 1.3° |
  | 10° | 16 | ≈ 0.8° |
  | 30° | 5 | ≈ 8.4° |
  | 30° | 10 | ≈ 4.2° |
  | 30° | 16 | ≈ 2.6° |

  Doubly plunging folds plunge gently. Hinge-line plunge classes run from subhorizontal (0–10°) to subvertical (Waldron &
  Snyder [2]).

### 3.3 En échelon and linkage

- **The rule** (Grasemann & Schmalholz 2012 [2, abstract]; Collignon, Fernández & Kaus 2015 [S]): two fold segments link
  when their across-strike offset D is less than about **0.6–0.8** of the low-limb-dip wavelength L. Above it they stay
  en échelon.
  - The 0.6 holds for linear viscous rock and the 0.8 for power-law rock.
  - The model value: D_crit ≈ 8 km at L ≈ 13.2 km.
  - Erosion raises the critical offset; a regional slope lowers it (Collignon et al. 2015 [S]).
- At 28 % shortening, the modelled segment offsets match today's Zagros segments (Collignon et al. 2015 [S]).

### 3.4 Finding the strike from what the game holds (no new data)

**(a) The province's outline.**
- The FoldedBelt nodes form bands along the boundary: the wedge nodes off a plateau.
- The orientation of the band is the strike. It can be found from the doubled-angle orientation tensor (the structure
  tensor) of the smoothed province indicator, or of its distance-to-edge field.
- The doubled angle makes a strike an axis, so the two flanks agree.
- On a plateau with no band, there is no strike.

**(b) The height field's regional gradient.**
- The pro and retro flanks fall across the strike at 2.17° and 6°.
- Smoothed over the belt's width (hundreds of km), the gradient's orientation tensor gives the strike, and its sign
  gives the vergence (downhill is toward the foreland).
- The 8 km ground's valleys add noise at short scales. On a level plateau the gradient vanishes.

**(c) The truth.**
- The macro solve's `dist_m` to the boundary has the shortening direction as its gradient, and the side gives the
  vergence.
- It is thrown away today. Shipping it is A5's ask: 1 byte a node for the strike (0.7° steps) = 8.87 MB a planet raw
  [A, A6's arithmetic], or 3 bits in the province byte (C11 (b), 22.5° steps).
- The bench can measure the error of (a) and (b) against (c) before any ask.

None of (a)–(c) is a physical law; they are the ways to READ a law's output.

---

## 4. Thrusts

### 4.1 Spacing

- **Ruh, Kaus & Burg 2012, Eq. 11 [S].** At a single frictional détachement the wedge's toe jumps forward by
  `L_W = 2·H_S·tan θ` when the basal yield stress ahead of it is exceeded.
  - H_S is the sequence thickness. θ is the dip of the new shear band. In the models it first follows the Arthur angle
    rather than the Coulomb angle, independent of the détachement's strength, because σ₁ is near-horizontal ahead of
    the toe.
  - "Spacing between thrust ramps depends on the thickness of the cover sequence."
  - With an upper weak layer, the frontal imbrication's wavelength follows the depth of that layer.
- **[A] The spacing over thickness, L_W/H:**

  | Friction | Coulomb angle | L_W/H | Arthur angle (ψ = 0) | L_W/H |
  |---|---|---|---|---|
  | φ = 30° | 30° | 1.15 | 37.5° | 1.53 |
  | φ = 45.8° (the game's μ) | 22.1° | 0.81 | 33.5° | 1.33 |
  | φ = 5° | 42.5° | 1.83 | 43.8° | 1.91 |

- **Ito & Moore 2021** [2, abstracts]: a block's width is set when it forms at the wedge front. It grows with the
  incoming sediment thickness. "Normalized width is sensitive to φ and relatively insensitive to φ_b and λ", and
  submarine and subaerial wedges follow one scaling law. Their w₀/H values were not read.
- **Marshak & Wilkerson 1992** [2, abstract]:
  - In sand models, the distance from the backstop to the first thrust is linear in the layer's thickness.
  - The spacing of the first two thrusts is "most likely a nonlinear function" of it.
- Panian & Wiltschko 2004/2007 [2, restated by Ito & Moore]: a homogeneous layer forms conjugate thrust pairs spaced
  about in proportion to its thickness.
- In mass-transport deposits, ramp spacing to thickness is about 5:1 [2, search text; the source was not identified].
  This is not a belt reading.

### 4.2 Ramp–flat geometry and repeated beds

- **The Valley and Ridge** (Sak et al. 2012 [S]):
  - Horses of uniform thickness repeat the Cambrian–Ordovician strata between the sole thrust in the Waynesboro and the
    roof thrust in the Reedsville.
  - The horses' hinge zones sit under the large surface anticlines (Suppe's fault-bend model).
  - Above the roof thrust, faults merge into bedding-parallel zones less than 30 cm thick.
- **The Zagros** (Alavi 2007 [S]): hinterland-dipping duplexes, out-of-sequence basement-rooted thrusts, and thrust
  nappes of cover strata and ophiolite near the NE boundary, at 2–3 km elevation.
- **Bed dips over a ramp** (Suppe 1983 [S abstract]): the hanging wall bends over the fault's bends. [A] A bed that rode
  up a ramp dips at the ramp's angle (θ above).
- **The Canadian Rockies Front Ranges** [2, search texts and the Welch & Shaw 2022 GSA handout read]:
  - One regional détachement, imbricate listric thrust sheets, break-forward sequence (Price & Fermor 1985).
  - Welch & Shaw's new section: several détachements and 77 km of shortening across it; footwall dips about 3.4°.
  - Each mountain is a thrust sheet with steep hinterland-dipping Paleozoic beds (Mount Rundle). Numbers for sheet
    spacing and dip were not found at source.

### 4.3 What is drawable as beds at 16 m–8 km

- **[A] A bed's outcrop on level ground** is `h/sin(dip)` wide. For a 69 m bed:

  | Dip | Outcrop width |
  |---|---|
  | 2° | 1 977 m |
  | 5° | 792 m |
  | 10° | 397 m |
  | 20° | 202 m |
  | 30° | 138 m |
  | 45° | 98 m |
  | 60° | 80 m |
  | 90° | 69 m |

  Every dip above about 2° shows as stripes on the 16 m ground. The 128 m level resolves dips up to about 30°. The 8 km
  rows resolve no single bed, only a province-scale mean.
- **What the field shows of a thrust** is a line along strike where the bed sequence restarts, older over younger: a
  jump in the bed index. Sheets 1–10 km apart (L_W ≈ 0.8–1.9 × the sheet's thickness) give repeated bands across the
  strike. Each sheet's beds dip toward the hinterland at the ramp angle near its ramp and lie flatter on its flat.
- **The pattern this gives:** the Front Ranges' repeated hogback ridges, a dip slope toward the hinterland and a scarp
  toward the foreland. The rocks are the same; only the arrangement is new.

---

## 5. The internal zone: cleavage, foliation and where the beds stop

### 5.1 Cleavage

**Engelder & Marshak 1985 [S, pp. 327, 335, 337].**
- Disjunctive cleavage forms in sedimentary rock that was never buried deeply. The paper's scope is under 6 km; its
  study areas never carried more than 6–8 km of overburden. It forms by rock–water interaction, with under 15 % strain
  by dislocation creep.
- **The French Alps' external zone** (Siddans 1977, their Fig. 12):
  - Jurassic marls under 3 km of overburden in the west show no cleavage.
  - Under about 12 km beneath the Embrunais nappes in the east, the cleavage is first spaced (about 20–50 % flattening),
    then slaty (60–90 %).
- **The Hercynian belt of Morocco** (Piqué 1982, their Fig. 13): spaced cleavage in the diagenetic zone, slaty cleavage
  in the anchizone and epizone, by illite crystallinity.
- **The Apennines** (Alvarez et al. 1978, their p. 337), cleavage strength against shortening:

  | Cleavage | Shortening |
  |---|---|
  | weak | ≤ 4 % |
  | moderate | 4–25 % |
  | strong | 25–35 % |
  | very strong | > 35 % |

  The spacing of the cleavage domains also depends on the rock.
- Cleavage can come with volume loss of up to 50 %. Ramsay & Wood 1973 allow only about 10 % by compaction alone.

**Other readings.**
- Well-developed cleavage occurs at **200–350 °C, burial depths of 7–12 km** (Sorkhabi, GEO ExPro "Folds and folding
  part II" [2]).
- In the Martinsburg slate, pressure-solution cleavage records ≥ 50 % layer-parallel shortening, much of it before the
  Alleghanian (Sak et al. 2012 [S]).
- Cleavage is axial-planar to the folds (Waldron & Snyder [2], a figure caption).

### 5.2 Metamorphic grade against depth, and where the beds stop

**The open textbook reading.** Physical Geology, 2nd ed. (Earle 2019, BCcampus, CC BY 4.0, read in the ACC adaptation
[2]) gives the mudrock series along a typical regional gradient of about 30 °C/km:

| Rock | Depth |
|---|---|
| slate | about 5–10 km |
| phyllite | 10–15 km |
| schist | 15–20 km |
| gneiss | 20–25 km |

- At 10 km the temperature is about 300 °C, at 20 km about 600 °C [2].
- Volcanic arcs have steeper gradients, 40–50 °C/km, and subduction zones colder ones, under 10 °C/km [2].

**[A] Reading these for the beds.**
- A slate keeps its beds visible, but the cleavage cuts them and is steep and axial-planar.
- From schist on, and certainly in gneiss, the original bedding is TRANSPOSED into a foliation. The visible layering is
  then a steep foliation along the strike, not the beds.
- No paper read gives a sharp depth for this. The 15–20 km band is the textbook's schist field, and it is a reading.

**Exhumation.**
- A rock at the surface came from the depth the erosion removed above it. That depth is the exhumation: the rock uplift
  less the surface uplift (the usual reference is England & Molnar 1990, *Geology* 18, 1173; not read).
- The macro solve integrates both, so it knows each node's exhumation. The row does not carry it.
- The temperature at that depth needs the body's geotherm. Earth's 25–30 °C/km is a named calibration until a heat-flow
  law per body exists.

---

## 6. Earth's picture: named places for the bench (readings only)

| Place | What a hillside shows | Numbers | Source |
|---|---|---|---|
| Zagros, Fars, the deformation front | gentle whale-back anticlines, en échelon | interlimb about 170° (dips about 5°), λ about 16 km, axial lengths to 100+ km, relief about 1 km | Alavi 2007 [S]; Mouthereau & Yamato 2011 [S abstract] |
| Zagros, central belt | open, mostly symmetric anticlines, angular cores | interlimb 110–140° (dips 20–35°) | Alavi 2007 [S] |
| Zagros, NE (High Zagros) | tight to isoclinal folds overturned to the SW, duplexes, thrust nappes | interlimb 0–70°; thrusts high-angle by back-rotation | Alavi 2007 [S] |
| Pennsylvania Valley and Ridge | long parallel ridges, steeper NW limbs | λ 7–12 km, hinges 50–60 km; second-order folds 1–3 km; 22 % shortening | Sak et al. 2012 [S] |
| Appalachian Plateau | broad gentle folds | λ 10 km, amplitude 100 m, limbs < 2° | Sak et al. 2012 [S] after Wedel 1932 |
| Jura (Faltenjura and Plateaujura) | closely grouped narrow anticlines; box folds over flat synclines | cover 0.8–2 km; shortening 0.17–0.24 | Ruh et al. 2012 [S]; Affolter & Gratier 2004 [S] |
| Canadian Rockies Front Ranges | repeated thrust sheets, steep hinterland-dipping carbonate ridges | about 200 km of belt shortening (Price 1981); McConnell thrust about 35 km of slip | [2] |
| French Alps' external zone | spaced cleavage turning slaty under the nappes | overburden < 3 → about 12 km; flattening 0 → 60–90 % | Engelder & Marshak 1985 [S] after Siddans 1977 |

---

## 7. Inputs, and the bed index on folded ground

### 7.1 Inputs

| Quantity | Law or calibration | Held, computable on both hosts, or a new field (size) |
|---|---|---|
| Bed thickness h | the body's (held) | held |
| Gravity g | the charter's | held |
| Cover thickness = détachement depth H_dec | the macro solve's deposit and subsidence | NEW: A6's ask, 1 B a node, 8.87 MB a planet raw [A]; already NEEDED by K3 law 7 |
| Cover stress σ̄ | the critical wedge's Coulomb state (a law the solve runs), or Zagros calcite twins 40 ± 15 MPa (named) | computable from the wedge's own calibration; or a named constant |
| Strike | the boundary's orientation (the solve's `dist_m` gradient) | derivable approximately from the province outline or the smoothed height (§3.4), or NEW 1 B (A5) |
| Vergence (pro/retro) | away from the boundary on both sides | derivable from the smoothed height's downslope, or 1 bit |
| Bulk shortening e (or total thickening ΔT) | area balance (§2.2 [A]) | NEW 1 B (the solve's influx integral); the regional height alone gives a lower bound with no new data |
| LPS share | Sak et al. 2012: 13–20 % (named) | constant |
| Exhumation depth | rock uplift less surface uplift | NEW 1 B (the solve's erosion integral) |
| Geotherm | Earth's 25–30 °C/km (named) until a heat-flow law | constant |
| Aspect ratio | buckle 5–10, forced 10–16, Zagros > 10 (named, with that spread) | constant + seed |
| Linkage offset | D/λ < 0.6–0.8 (Grasemann & Schmalholz 2012) | constant |
| Viscosity ratio R for the second-order folds | Sherwin & Chapple's 14–30, or Currie's 27 h (R ≈ 476) (named) | constant |
| Thrust angle θ | Coulomb or Arthur angle from the wedge's φ (the game's μ = 1.03) | computable |

### 7.2 A point's bed index on folded ground [A]

For a point p at radius r, with the strata's fixed radius r₀ and the bed thickness h:

```
b(p) = floor( (r − r₀ − Z(p, r)) / h )
Z(p, r) = U_s(p) + F(p) + T(p, r)
```

**U_s: the regional rock uplift.** This is K3 law 5's term: the belt's flank tilt, about 2°.

**F: the fold surface.** `F(p) = A(p)·P(φ(p))`.
- φ is a phase field. It runs across the strike at the local frequency 1/λ(p), oriented by the strike field, with a
  seed-hashed phase.
- P is the profile: cos φ for gentle folds, a triangle wave for chevrons, a trapezoid for box folds. A skew toward the
  vergence gives the steeper forelimb. Which profile, and where, is the bench's choice.
- The amplitude comes from the fold's shortening: for a chevron, `A = (λ/4)·tan θ` with `θ = acos(1 − e_fold)`.
- Past the lock-up dip of about 60°, the extra shortening goes to thickening and thrusting (Ramsay 1974). This is a law
  of the process, not a clamp.

**T: the thrust offsets.** Each thrust k is a surface R_k(s) that is flat at the détachement, ramps at θ, and is flat
again at the upper détachement. The sheets are spaced L_W = 2H tan θ across the strike.
`T = Σ_k δ_k·[r > R_k]`, where δ_k is the slip's vertical throw; the hanging wall reads older beds.

**The internal zone.** Past the exhumation threshold (the bench decides between the slate and schist fields, §5.2),
the bed index is replaced by a FOLIATION index. It has the same phase field's orientation, steep planes with dip δ of
60–90° toward the hinterland, and band spacing h·(1 − e).

**How the phase field is drawn.**
- A chart-free, seamless field with local orientation, frequency and a contrast-stable profile is the PHASOR NOISE
  method (Tricard et al. 2019 [2]). It sums oriented Gabor kernels at hashed points in the body's 3-D frame and takes
  the phase of the sum.
- Each kernel's envelope is elongated along the strike by the aspect ratio. That gives doubly plunging fold segments,
  linked or en échelon, with no global along-strike coordinate.
- This is an ALGORITHM. Its parameters come from the laws above.
- It needs sine, cosine and arctangent. The integer recipe (F7, F8) has none today; integer trig would be a recipe
  change.

**What this gives the ground.**
- A bed's contact on the ground is the level set of `r − r₀ − Z`. Its dip is `atan|∇Z|`.
- The 16 m and 128 m solves already read each point's bed's erodibility (B202). Folded hard and soft beds should
  therefore carve strike ridges, hogbacks and zig-zag ridges at plunging noses by the existing erosion law.

---

## 8. Recommended law set (bench first)

1. **Strike.** Read it from what the game holds: the structure tensor of the FoldedBelt band, and of the
   belt-scale-smoothed height. Measure the angle error on the bench against the solve's own `dist_m` gradient. Ask for
   the strike byte (A5) only if the pictures need it.
2. **Belt-scale wavelength.** Biot 1961's gravity-buckling law: `λ = 2πH_dec·√(σ̄/(2Δρ g H_dec))`.
   - H_dec is the cover thickness (A6).
   - Bench two stress calibrations. (a) The game's own critical-wedge Coulomb state, Taiwan's frictions:
     λ/H ≈ 3.9–4.2, with g cancelling. (b) The Zagros calcite-twin stress, 40 ± 15 MPa (named): λ ≈ 13–19 km at 7 km of
     cover; the observed value is 15.8 ± 5.3 km.
   - The thrust-spacing law `L_W = 2H tan θ` (Ruh et al. 2012) beside it, for frictional covers.
3. **Second-order folds.** Biot/Schmid–Podladchikov multilayer buckling of the game's own 69 m beds:
   `L = m^{1/3}·2πh (R/6)^{1/3}`, about 1.4–7 km for R = 14–476 (named: Sherwin & Chapple 1968, Currie et al. 1962).
4. **Amplitude.** The chevron (or sinusoid) line-length law, with `e_fold` from the area balance of the node's
   thickening and LPS 13–20 % (named, Sak et al. 2012). Lock-up at about 60° (Ramsay 1974), then thrusts.
5. **Length and arrangement.** The aspect ratio, named 5–16 (Sattarzadeh 2000; Sak 2012; Alavi 2007), drawn by
   strike-elongated kernels. Linkage below D/λ ≈ 0.6–0.8 (Grasemann & Schmalholz 2012).
6. **The internal zone.** Exhumation from the solve (a new byte). Slaty cleavage from about 6–12 km (Engelder &
   Marshak 1985; Siddans 1977). Foliation in place of beds from about 15–20 km at Earth's 30 °C/km (named, Earle 2019).
7. **Benches.**
   - Side views and maps at a young belt (Zagros-like: the folds still rising) and an old one (Valley-and-Ridge-like:
     only eroded beds).
   - Readings against §6: λ/H, limb dips from front to back, aspect ratios, and the outcrop stripes at 16 m.

## 9. Open questions for the owner

1. **Should the folds shape the ground, or only the beds?**
   - In a young belt the folds ARE the topography (the Zagros, 1 km of relief). In an old belt the topography comes
     only from differential erosion of the folded beds, which the per-bed erodibility already does.
   - Feeding F(p) into the 128 m and 16 m solves as uplift (like B214's asset forms) is a larger change than the bed
     index alone.
2. **Which stress calibration?** The game's critical wedge (Taiwan's frictions, λ ≈ 4 H) or the Zagros measured stress
   (λ ≈ 2 H)? Nature differs by the détachement (salt or shale), and the game holds no such word. Should the
   détachement kind become a law (evaporites from the climate and the basin's history), or a named spread?
3. **The SL6 asks, each 1 B a node (8.87 MB a planet raw; the compressed size UNMEASURED):**
   - the cover thickness (A6, already needed);
   - the bulk shortening or thickening;
   - the exhumation depth;
   - the strike, only if the derivation fails the bench.
4. **The internal zone's rocks.** FoldedBelt has shale, slate, granite and quartzite. Phyllite, schist and gneiss do not
   exist as strata. Should the exhumation select new substances (a generator change), or should slate and granite stand
   in?
5. **The fold's share of the shortening.** No law found gives the split between layer-parallel shortening, folding and
   thrusting. Accept LPS 13–20 % as a named calibration, or give all shortening to the folds?
6. **The float fence.** The phase field needs integer sine, cosine and arctangent in the recipe. Is a recipe change
   acceptable, or should the profile be built from integer-only kernels (triangle and parabolic pieces)?
7. **Gaps found.** The Jura's fold wavelength and the Rockies' thrust-sheet spacing were not found at source. Ito &
   Moore 2021's w₀/H, Ramsay 1974's lock-up and Suppe & Medwedeff 1990's forelimb law sit behind walls. Should the
   owner fetch any of them before the bench?

---

## 10. References

| Reference | Read as |
|---|---|
| Affolter, T. & Gratier, J.-P. 2004. Map view retrodeformation of an arcuate fold-and-thrust belt: the Jura case. *J. Geophys. Res.* 109, B03404. doi:10.1029/2002JB002270 | [S] |
| Alavi, M. 2007. Structures of the Zagros fold-thrust belt in Iran. *Am. J. Sci.* 307, 1064–1095. doi:10.2475/09.2007.02 | [S] |
| Biot, M.A. 1961. Theory of folding of stratified viscoelastic media and its implications in tectonics and orogenesis. *GSA Bull.* 72, 1595–1620 | [2] via Schmalholz & Mancktelow 2016 |
| Biot, M.A. 1964a. Theory of internal buckling of a confined multilayered structure. *GSA Bull.* 75 | [2] |
| Collignon, M., Kaus, B.J.P., May, D.A. & Fernández, N. 2014. Influences of surface processes on fold growth during 3-D detachment folding. *Geochem. Geophys. Geosyst.* 15. doi:10.1002/2014GC005450 | [S] |
| Collignon, M., Fernández, N. & Kaus, B.J.P. 2015. Influence of surface processes and initial topography on lateral fold growth and fold linkage mode. *Tectonics* 34. doi:10.1002/2015TC003843 | [S] |
| Currie, J.B., Patnode, H.W. & Trump, R.P. 1962. Development of folds in sedimentary strata. *GSA Bull.* 73, 655–673 | [2] |
| Earle, S. 2019. *Physical Geology*, 2nd ed. BCcampus (CC BY 4.0), read in the ACC adaptation (M. Leatherman) | [2] |
| Engelder, T. & Marshak, S. 1985. Disjunctive cleavage formed at shallow depths in sedimentary rocks. *J. Struct. Geol.* 7, 327–343. doi:10.1016/0191-8141(85)90039-2 | [S], pp. 327, 335, 337 |
| Fernández, N. & Kaus, B.J.P. 2014. Analytical and numerical investigation of 3D multilayer detachment folding. In *Mathematics of Planet Earth*, Lecture Notes in Earth System Sciences, 757–761. doi:10.1007/978-3-642-32408-6_163 | [S] |
| Grasemann, B. & Schmalholz, S.M. 2012. Lateral fold growth and fold linkage. *Geology* 40, 1039–1042. doi:10.1130/G33613.1 | [2] |
| Hudleston, P.J. & Treagus, S.H. 2010. Information from folds: a review. *J. Struct. Geol.* 32, 2042–2071 | [2] |
| Ito, G. & Moore, G. 2021. Widths of imbricate thrust blocks and the strength of the front of accretionary wedges and fold-and-thrust belts. *Tectonophysics* 799. doi:10.1016/j.tecto.2020.228704 | [2] |
| Marshak, S. & Wilkerson, M.S. 1992. Effect of overburden thickness on thrust belt geometry and development. *Tectonics* 11. doi:10.1029/92TC00175 | [2] |
| Mouthereau, F. & Yamato, P. 2011. Rheology of large-scale Zagros folding. EGU2011-13838 | [S] |
| Mouthereau, F. et al. 2007. Tertiary sequence of deformation in a thin-skinned/thick-skinned collision belt: the Zagros Folded Belt (Fars, Iran). *Tectonics* 26, TC5006. doi:10.1029/2007TC002098 | [2] |
| Ruh, J.B., Kaus, B.J.P. & Burg, J.-P. 2012. Numerical investigation of deformation mechanics in fold-and-thrust belts: influence of rheology of single and multiple décollements. *Tectonics* 31, TC3005. doi:10.1029/2011TC003047 | [S] |
| Sak, P.B., McQuarrie, N., Oliver, B.P., Lavdovsky, N. & Jackson, M.S. 2012. Unraveling the central Appalachian fold-thrust belt, Pennsylvania. *Geosphere* 8(3). doi:10.1130/GES00676.1 | [S] |
| Schmalholz, S.M. & Mancktelow, N.S. 2016. Folding and necking across the scales: a review of theoretical and experimental results and their applications. *Solid Earth* 7, 1417–1465. doi:10.5194/se-7-1417-2016 | [S] |
| Schmalholz, S.M., Podladchikov, Y.Y. & Burg, J.-P. 2002. Control of folding by gravity and matrix thickness. *J. Geophys. Res.* 107. doi:10.1029/2001JB000355 | [2] |
| Sherkati, S., Letouzey, J. & Frizon de Lamotte, D. 2006. Central Zagros fold-thrust belt (Iran). *Tectonics* 25. doi:10.1029/2004TC001766 | [2] |
| Sherwin, J. & Chapple, W.M. 1968. Wavelengths of single layer folds: a comparison between theory and observation. *Am. J. Sci.* 266, 167–179. doi:10.2475/ajs.266.3.167 | [S], p. 167 |
| Sorkhabi, R. Folds and folding, part II. GEO ExPro | [2] |
| Suppe, J. 1983. Geometry and kinematics of fault-bend folding. *Am. J. Sci.* 283, 684–721. doi:10.2475/ajs.283.7.684 | [S], p. 684 |
| Tricard, T., Efremov, S., Zanni, C., Neyret, F., Martínez, J. & Lefebvre, S. 2019. Procedural phasor noise. *ACM Trans. Graph.* 38(4), 57. doi:10.1145/3306346.3322990 | [2] |
| Waldron, J.W.F. & Snyder, M. *Geological Structures: a Practical Introduction*, §1.05 Folds (LibreTexts) | [2] |
| Yamato, P., Kaus, B.J.P., Mouthereau, F. & Castelltort, S. 2010. Importance of multi-layering and rheology for crustal folding processes. EGU2010-7776-1 | [S] |
| Yamato, P., Kaus, B.J.P., Mouthereau, F. & Castelltort, S. 2011. Dynamic constraints on the crustal-scale rheology of the Zagros fold belt, Iran. *Geology* 39, 815–818. doi:10.1130/G32136.1 | [2], UNIGE abstract |

Downloads are in the scratchpad's `dl_folds/`, one folder a source, as untrusted data; the arithmetic is in its `tools/`.
