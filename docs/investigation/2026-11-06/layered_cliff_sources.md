# The layered-rock cliff law's sources (ruling B193)

Read-only literature study, 2026-11-06. It follows `cliff_law_sources.md` (Culmann's rock-mass law, which only steepens
mountainsides) and does not repeat it. The question here is THE LAYERED-ROCK CLIFF LAW: a hard bed over soft beds is
undercut, fails in blocks along its joints, stands as a near-vertical wall about its own thickness tall, and sheds a talus
apron at the angle of repose.

What the game holds, as read for this study:
- Horizontal beds at fixed radii. A hard bed is one `StrataTable::sediment_m` thick (20–80 m; 69 m on the home planet) and
  the spacing is two beds (138 m) (`vd_terrain::body`, `BEDS_PER_SPACING`).
- Each bed hard or soft by a seed draw; each province has a soft pair and a hard pair of rocks
  (`vd_terrain::strata::Province::rocks`).
- Each rock's intact tensile strength T (`tensile_strength_mpa`: shale 3, sandstone 5, limestone 6, marble 7, slate 8,
  granite 10, andesite 10, basalt 12, gabbro 12, quartzite 15 MPa).
- An erodibility per PROVINCE, `K ∝ (mean T of its four rocks)⁻²` (`Province::erodibility_q8`, Sklar & Dietrich 2001).
  **A hard bed and the soft bed under it read the same K today.**
- The 128 m / 16 m law: `S = (U/(K·Q))^(1/n)`, n = 2.2 (Adams et al. 2020), held at `S_c = tan 35°`
  (`vd_terrain::fine::l1`). The hold at tan 35° is exactly what forbids a cliff.

**Marks.**
- **[S]** read at source (the paper or the author's own manuscript).
- **[C]** read in the authors' own published model code (GitHub / CSDMS).
- **[2]** secondary: an abstract, a poster's text, or another paper's restatement.
- **[A]** my own arithmetic or derivation on the published equations; scripts in the session scratchpad, not the repo.

**Access.** The Wiley (AGU, ESPL), GeoScienceWorld (Geology, Lithosphere) and Elsevier full texts sit behind bot walls
from this machine. These papers were therefore read only through their abstracts, their authors' code, or other papers:
- Glade 2017; Glade & Anderson 2018; Ward 2011; Ward 2019; Forte 2016;
- Kirkby & Statham 1975; Statham 1976; Carson 1977;
- Howard & Selby 1994/2009; Howard 1995;
- Hales & Roering 2005/2007; Kogure & Matsukura 2010; Hayakawa & Matsukura 2010; Young & Ashford 2008; Siman-Tov 2017.

---

## 1. Glade, Anderson & Tucker 2017: block-controlled hillslope form

**Citation.** Glade, R. C., Anderson, R. S. & Tucker, G. E. (2017). Block-controlled hillslope form and persistence of
topography in rocky landscapes. *Geology* 45(4), 311–314. doi:10.1130/G38665.1.

**Sources read.**
- The paper itself was not read.
- The abstract and the CSDMS 2016 poster's text [2]. The poster's equations are images and could not be read.
- The authors' model `Hogback.m` (github.com/Glader011235/Hogback, 2017-11-08; its header says the parameters match the JGR
  paper of item 2) [C].

**The model's rules [C].** A resistant layer of thickness h_r dips at β over soft rock.
- **Soft rock makes soil:** `ẇ = ẇ₀·exp(−H/H_w)`, with ẇ₀ = 1·10⁻³ m/yr on bare shale and H_w = 0.1 m (the Heimsath
  et al. 1997 form).
- **Soil moves:** `q = −k·S·h*·(1 − exp(−H/h*))`, with k = 0.5 m/yr and h* = 0.2 m (Johnstone & Hilley 2014).
- **The resistant layer never weathers in place; it only releases blocks.**
  - A row of blocks is released when the drop from the layer's lowest cell to the slope cell below reaches `drop` = 3 m.
  - The poster states the release rule in terms of the block size D (the joint spacing) and the dip β, but the image could
    not be read.
  - On release, h_r/D blocks are set in the adjacent downslope cells, and the layer's crest drops by D·sin β.
- **Block size** is the joint spacing: D = 1 m (height = width), in a 1 m layer dipping 30°.
- **A block weathers at a constant rate:** ẇ_b = 1·10⁻⁵ m/yr when bare, times exp(−H/H_w) under soil. That is 100×
  slower than the shale. A block is removed once it is 0.2 m tall.
- **A block moves one cell downslope** when the drop from its top to the next cell reaches twice its current height.
- **The base:** the channels incise at 3·10⁻⁵ m/yr.

**Analytic result [2].** This is my reading of the poster's words; the Geology form was not seen.
- At steady state the soil flux grows linearly from the divide, so the soil-transporting ("effective") slope is
  `S_eff = E·x / (k·h*·(1 − e^(−H/h*)))`.
- Blocks dam the soil, so the mean slope exceeds S_eff by a term in block size over block spacing:
  `S̄ ≈ S_eff + D/x_s`.
- The talk slides state "S ∝ D" and a constant block velocity.
- Blocks shrink and spread downslope, so the ramp is concave.
- In their run, blocks add about 60 m of relief against a no-block control.

**Confidence.** The rules are [C]. The analytic form is [2] and unverified at source.

**For the game.** The slope under a hard bed whose debris is being removed is not talus at repose. It is a blocky ramp:
- its mean slope is the soil-transport slope plus D/x_s;
- D comes from the hard bed's joint spacing (item 7).

On the 16 m ground D/x_s is a sub-cell slope term. At the 1 m volume the blocks become objects.

---

## 2. Glade & Anderson 2018: the quasi-steady layered hillslope, analytic

**Citation.** Glade, R. C. & Anderson, R. S. (2018). Quasi-steady evolution of hillslopes in layered landscapes: an analytic
approach. *JGR Earth Surface* 123, 26–45. doi:10.1002/2017JF004466.

The paper is bronze open access but behind a bot wall, so it was **not read**.

**From the abstract [2].**
- A geometric analysis ties the structural dip to the erosion rates.
- The model reaches quasi-steady state by adjusting soil depth, erosion rate and block velocity along the ramp.
- Closed forms relate ramp length, slope, block size and dip to the incision rate, the block velocity and the block
  weathering rate.

**From the CSDMS 2018 talk [2].**
- The ramp is self-organised: a constant block velocity, block size falling with distance, and S ∝ D.
- A ramp-length formula ending in tan β appears on one slide, but its glyphs are unreadable in the PDF.

**My reconstruction [A].** These are not the paper's equations.
- **The geometry.** Base level falls at ė. A layer dipping β then shifts down-dip at V = ė/tan β. On the anti-dip ramp
  of slope S, the local erosion rate is **E = ė·(1 + S/tan β)**. On the dip slope (S = −tan β) E = 0: the layer top
  does not erode, as in the code.
- **How far blocks travel.** A block of initial size D₀ weathers at ẇ_b and moves at mean speed v̄_b. It lives D₀/ẇ_b and
  travels **L_b = v̄_b·D₀/ẇ_b**, with D(x) = D₀ − ẇ_b·x/v̄_b. With S ∝ D this gives the concave ramp.
- **Horizontal beds.** As β → 0, V → ∞ and the dip analysis degenerates. Horizontal beds need item 8's continuity
  instead.

**Confidence.** [2] for the paper. The geometry is [A].

**For the game.** Today's beds are horizontal, so the dip results apply only where a later step tilts beds. The
block-travel length L_b is the apron's reach where the debris is not buried (item 5).

---

## 3. Ward, Berlin & Anderson 2011 (not "Ward, Anderson & Haff"): cliff and debris rules

**Citation.** Ward, D. J., Berlin, M. M. & Anderson, R. S. (2011). Sediment dynamics below retreating cliffs. *ESPL* 36(8),
1023–1043. doi:10.1002/esp.2129. No paper with Haff as an author was found.

**From the abstract [2].**
- The setting is arid, horizontally bedded rock, where cliff retreat is the response to base-level fall.
- In a 2D rules-based model, a cliffband retreats once its vertical height exceeds a threshold. That threshold is set by
  channel incision on the plinth below.
- The debris spreads over the plinth by local topography and distance, weathers in place, and armours the plinth.
- Capping the rockfall rate usually removed the plinth entirely.

**The rules in Ward's own code [C].** LEMming 0.15 (`csdms-contrib/lemming`) is the 2011 model; LEMming2
(`ddoubleprime/LEMming2`) is the 2019 one.
- **The rockfall source.** A cell is a source where its slope exceeds a per-rock threshold and its curvature is below 0.
  The caprock's threshold is a slope of 3 (71.6°) in the LEMming 0.15 cliff input and 1.7 (59.5°) in LEMming2.
- **The failure.** A randomly chosen source drops to its lowest lower neighbour. `RF_Ht`, the typical rockfall height, is
  "usually the thickness of the hardcap".
- **The debris in LEMming 0.15.** It is spread with a probability that is the product of:
  - exp(−d/100 m);
  - (1.1 − S)⁺, so nothing is deposited above 47.7°;
  - an erf of curvature;
  - a 30° cone about the source's aspect, only below the failure's base.
- **The debris in LEMming2.** A shallow-landslide routine sets the debris at a 30° angle of repose, expanded by
  ρ_rock/ρ_regolith.
- **The debris then weathers** to regolith at its own rate (0.001–0.005 m/yr in the inputs).
- **The caprock's fluvial erodibility** is K₀/200.

**No mechanics.** No tensile or cantilever test, no undercut ratio and no joint geometry appear. Every threshold is a
named model choice, a knob in the game's sense.

**On the retreat rate [2].**
- Haviv et al. 2010 (*JGR* 115, F03028, doi:10.1029/2008JF001187): a caprock knickpoint retreats at the downstream
  incision rate divided by the channel gradient where the rock beneath the caprock is weak or vertically jointed. Coupling
  starts once that face reaches a threshold height for shear or buckling failure.
- Schmidt 1989 (*ESPL* 14:93–105, doi:10.1002/esp.3290140202): Colorado Plateau scarps retreat 0.5–6.7 km/Myr, controlled
  by the caprock's thickness and resistance.

**For the game.** Take the geometry of the rule: retreat follows the foot's incision, and the debris is shed below. The
thresholds are replaced by item 6's laws.

---

## 4. Howard & Selby 1994 / 2009 and Howard 1995: scarps, cliffs and debris slopes

**Citations.**
- Howard, A. D. & Selby, M. J. (1994). Rock slopes. In Abrahams & Parsons (eds), *Geomorphology of Desert Environments*,
  Chapman & Hall, 123–172.
- Howard, A. D. & Selby, M. J. (2009). Rock slopes. 2nd ed., Springer, ch. 8. doi:10.1007/978-1-4020-5719-9_8.
- Howard, A. D. (1995). Simulation modeling and statistical classification of escarpment planforms. *Geomorphology* 12,
  187–214. doi:10.1016/0169-555X(95)00004-O.

**None of the three was read.** The secondary picture (Shmilovitz et al. 2024, §1.2 [S of their review]; Bithell et al.
2014 [S]):
- **The debris budget.** A cliff stays free where the debris below it is weathered and removed as fast as it is made. It is
  buried where production outpaces removal (Schumm & Chorley 1966; Carson & Kirkby 1972; Selby et al. 1982).
- **Breakdown first.** Debris coarser than wash can carry must be broken down before it can leave (Koons 1955;
  Howard & Selby 2009).
- **Encyclopedic restatements [2, weak].** A thin caprock gives low cliffs that retreat fast; a strong caprock gives a
  higher cliff, because more undermining is needed to fail it.
- **No quantitative rule** (a thickness ratio or a rate ratio) from Howard & Selby was found.

**Shmilovitz et al. 2024 [S]** is the modern numerical form of that budget. Citation: Shmilovitz, Y., Tucker, G. E., Rossi,
M. W., et al. (2024), Impacts of rainstorm intensity and temporal pattern on caprock cliff persistence and hillslope
morphology in drylands, *JGR-ES* 129, e2023JF007478, doi:10.1029/2023JF007478, open access.

*Its equations [S].*
- The exposed caprock retreats parallel at a horizontal rate ω_h, whose vertical equivalent is **W = ω_h·S** (Eq. 11).
- That rate is slowed under debris: **ω_h = W_h·exp(−H/H_c)** (Eq. 12), with H_c = 0.5 m and W_h 0.01–0.02 m per storm.
- **A whole slab fails** once the gradient from the caprock's base to the next downslope node exceeds a strength threshold
  (after Glade 2017 and Ward 2011). The slab is as thick as the incipient fracture spacing.
- **The debris is deposited non-locally:** `D_ls = q_ls/L` with `L = λ/(1 − (S/S_c)²)` (Carretier et al. 2016). λ is the
  cell width and S_c is the debris' angle of repose: 33° in most runs, 40° in the control.
- **The clasts split in half** at a rate ΔF = 10⁻⁴ per storm (the mARM model; calibrated on dated Negev surfaces).
- **Wash** follows Meyer-Peter–Müller by size class with Komar's hiding (b = 0.086, α = −0.68). The soil has porosity
  0.2 and density 2 000 kg/m³.

*Its results [S].*
- With no transport, the model reproduces the Fisher–Lehmann core (item 5).
- Cliff height grows with **finer** cliff debris and **stronger** storms.
- With median debris over 100 mm the cliff is buried even at 1.5× the 100-year Negev storm.
- With finer debris the cliff persists only with storms at or above that 100-year storm.

**Confidence.** Howard & Selby: [2] only. Shmilovitz: [S].

**For the game.** Whether a cliff is exposed is a budget: the cliff's debris supply against the slope's removal
capacity. The game holds the discharge and Shields for wash. The block-breakdown rate (item 7) has no law. The
storm-intensity dependence needs a storm statistic the game's mean climate does not hold.

---

## 5. Talus: angle, the buried core, and the apron

### 5a. Fisher 1866 / Lehmann 1933: the cliff that buries itself

**Citations.**
- Fisher, O. (1866). On the disintegration of a chalk cliff. *Geol. Mag.* 3, 354–356. doi:10.1017/S0016756800167573.
- Lehmann, O. (1933). *Morphologische Theorie der Verwitterung von Steinschlagwänden*. Vierteljahrsschr. Naturf. Ges.
  Zürich 78. Not read.
- Read in Bakker, J. P. & Le Heux, J. W. N. (1946), Projective-geometric treatment of O. Lehmann's theory of the
  transformation of steep mountain slopes, *Proc. KNAW* 49, 533–547 [S, dwc.knaw.nl]. Also restated in Bithell, Richards
  & Bithell 2014, *ESPL* 39, 1601–1610, doi:10.1002/esp.3548 [S, Cambridge repository].

**Assumptions.**
- A cliff of height h and face angle β retreats parallel by weathering of its exposed face only.
- The debris lies as a planar talus at angle α at its foot, and the rock under the talus is protected.
- The volumes relate as **rock = (1 − c) × talus**:
  - c = 0 is Fisher's equal volumes;
  - c > 0 means the talus is bulked by its pores;
  - c < 0 means part of the debris is removed.

**The equations [S].** The origin is at the original foot. With a = cot α and b = cot β:

    (dx − b·dy)(h − y) = (1 − c)·y·(a·dy − dx)                           (B&LH Eq. 1)
    dx/dy = [b·h + (a − ac − b)·y] / (h − c·y)                            (Eq. 2)
    x = k(l + m)·ln(m/(m − y)) − k·y,   k = (a − ac − b)/c,  l = b·h/(a − ac − b),  m = h/c     (Eq. 4)
    vertical cliff (b = 0):  x = a·h·(1 − c)/c² · ln(h/(h − c·y)) − a·(1 − c)·y/c                (Eq. 5)
    Fisher (c = 0, β = 90°):  y² = 2·h·x·tan α            (a semi-parabola)                       (Eq. 6)
    c → −∞ (no debris kept):  y = x·tan α                 (Richter's straight slope at the talus angle)  (Eq. 7)

- When the talus reaches the plateau (y = h), the core's tangent equals the talus angle (Eq. 8).
- Bakker & Le Heux quote the talus maxima of Piwowar and Stiny as **26°–43° by rock**.

**Checks.**
- Hutchinson 1998 (*ESPL* 23, 913–926) [2]: a 1.75 m chalk ditch; its NE face matched Fisher–Lehmann.
- Bithell 2014's discrete-element screes [S]:
  - Fisher's parabola fits the rock core best, with an effective height.
  - The final scree slope depends only weakly on the particles' friction: slope ≈ 0.043·φ_particle + 17.5° (r 0.89).
  - Weak downslope coarsening comes from repeated avalanching.
  - The authors conclude that dry scree evolution is mainly geometric.

**Worked geometry [A].** Fisher (c = 0), at the moment the talus reaches the top:
- the core's top has receded h·cot α/2;
- the talus toe stands h·cot α/2 in front of the original foot;
- the apron's horizontal run is h·cot α.

Volume check: rock removed = talus = h²·cot α/6.

For the home planet's 69 m hard bed at α = 35°: 49 m recession, 49 m toe, 99 m apron.

With c = 0.2 / 0.3 / 0.4 (vertical cliff, Eq. 5), the recession at burial is 0.66 / 0.63 / 0.59 h, against Fisher's
0.71 h.

### 5b. Kirkby & Statham 1975; Statham 1976: rockfall-fed screes

**Citations.**
- Kirkby, M. J. & Statham, I. (1975). Surface stone movement and scree formation. *J. Geol.* 83, 349–362.
  doi:10.1086/628097.
- Statham, I. (1976). A scree slope rockfall model. *Earth Surf. Processes* 1, 43–62. doi:10.1002/esp.3290010106.

Neither was read; the travel-distance equation was not obtained. As restated by Bithell 2014 [2]:
- A falling stone's energy balance on the scree uses Coulomb friction.
- Rockfall momentum keeps the scree **below** the angle of repose while the cliff is a large share of the slope's
  height. The scree converges to the angle of repose as it climbs.
- Rockfall makes the scree concave.
- Large boulders roll to the foot, so the scree coarsens downslope.

### 5c. The angle of repose as a law

- **Carson 1977** (*ESP* 2, doi:10.1002/esp.3290020408) [2]: talus stands near the angle of repose of angular debris,
  about 35°, and can lie lower.
- **No law from lithology** to the talus angle was found. The 26–43° range (Piwowar and Stiny via B&LH) is an Earth
  calibration.
- **Gravity.**
  - Kleinhans et al. 2011 (*JGR Planets* 116, E11004, doi:10.1029/2011JE003865) [2]: rotating drums on parabolic flights
    at 0.1 and 0.38 g. The static angle rose by about 5° and the dynamic angle fell by about 10°.
  - Atwood-Stone & McEwen 2013 (*GRL*, doi:10.1002/grl.50586) [2]: active Martian dune lee faces stand at 30–34°, inside
    Earth's 30–35°, so there is no significant g dependence in the field.

### 5d. Hales & Roering 2005 / 2007: frost cracking and scree supply

**Citations.**
- Hales & Roering 2005, *Geology* 33, 701–704, doi:10.1130/G21528.1.
- Hales & Roering 2007, *JGR* 112, F02033, doi:10.1029/2006JF000616.

Neither was read. As restated [2]:
- The frost-cracking intensity is the thermal gradient summed while the rock sits in the frost-cracking window,
  −3 °C to −8 °C (Anderson 1998).
- Later work multiplies it by a water-availability term.
- Scree production in New Zealand's Southern Alps peaks with that intensity, which is a climatic control.

**Confidence.**
- Fisher–Lehmann: [S].
- Kirkby & Statham, Carson, Hales & Roering: [2].
- The g-dependence: [2].

**For the game.**
- The apron is pure geometry from h, α, c and the removal. It needs no g, and on a 16 m ground it spans 3–6 cells per
  hard bed.
- α is a material constant per debris rock: an Earth calibration.
- c (bulking or removal) is a calibration where removal is not solved, or a result where it is.

---

## 6. When an overhanging hard bed fails: tension (cantilever) and joints (toppling)

### 6a. The cantilever with the rock's tensile strength

**Sources [S].**
- Tokashiki, N. & Aydan, Ö. (2010). The stability assessment of overhanging Ryukyu limestone cliffs with an emphasis on the
  evaluation of tensile strength of rock mass. *J. JSCE C* 66(2), 397–406. doi:10.2208/jscejc.66.397. J-STAGE, open.
- Attree, N., et al. (2018). Tensile strength of 67P/Churyumov–Gerasimenko nucleus material from overhangs. *A&A* 611, A33.
  doi:10.1051/0004-6361/201732155. arXiv:1712.07508.

**The equations.** For an overhang of length L (the undercut depth) and height h:

    bending:  σ_max = 6M/h²,   M = ∫₀^L x·ρ·g·h(x) dx
    rectangle:   σ_max = 3·ρ·g·L²/h     ⇒   L_c = √( σ_t·h / (3·ρ·g) )                (T&A Eq. 2; Attree Eq. 2)
    trapezium (α_h = h_far/h_base):  σ_max = (6ρgL²/h_b)·(1/2 − (1 − α_h)/3)          (Attree Eq. 3)
    shear on the vertical plane:  L_c = c/γ   (independent of h)                     (T&A Eq. 1)
    regime boundary:  bending governs while  h < 3c²/(σ_t·γ)                          [A, from Eqs. 1–2]

**Calibration and checks.**
- Tokashiki & Aydan collected 152 cases with notches of 4–40 m. For the Ryukyu limestone rock mass they take
  **σ_t = 250 kPa** at γ = 25 kN/m³, an order below the intact rock. c/σ_t is 1.27–2.0.
- Their finite elements give a top tensile stress about 25 % below the beam theory. Failure is tensile.
- Attree applies the same law under a comet's gravity, finding σ_t of about 1 Pa at the metre scale. **The law already
  carries g across bodies.**

**Confirmations [2].**
- Hayakawa & Matsukura 2010 (*Eng. Geol.* 116, 178–183, doi:10.1016/j.enggeo.2010.08.004): Niagara's caprock stays stable
  until undercut by tens to over a hundred metres, while the real notch is at most 10 m. So recession there is not notch
  collapse.
- Kogure & Matsukura 2010 (*ESPL* 35, doi:10.1002/esp.1940): limestone sea cliffs collapse at a notch depth of 0.5–0.7 of
  the cliff's seaward length (triangular failure) or 0.7–0.9 (quadrangular). They use the rock-mass strength with a scale
  effect.
- Young & Ashford 2008 (*ESPL* 33, 1661–1677, doi:10.1002/esp.1636): cantilevered sea cliffs failed in tension.
- Siman-Tov, Katz & Matmon 2017 (*Eng. Geol.* 220, 164–174, doi:10.1016/j.enggeo.2017.02.008): the largest falling boulder
  is predicted by the cantilever critical length **with the tensile strength reduced for size**. Intact strength predicts
  ledges far longer than observed.

### 6b. Jointed blocks: toppling needs no strength

**Source.** Goodman & Bray 1977 (*Toppling of rock slopes*, ASCE Specialty Conf., Boulder, 2, 201–234), as used in Lamb, M.
P. & Dietrich, W. E. (2009), *GSA Bull.* 121, 1123–1134, doi:10.1130/B26482.1 [S of the restatement].
- A block of height H and width L on a base tilted θ topples under gravity alone when **tan θ > L/H**.
- Toppling beats sliding for H/L > 0.5 at a joint friction of 45° (Selby 1993).

**The undercut block [A].** A joint-bounded block of width w sits on a horizontal soft bed undercut by u, with no tension
across the joint behind it. Its weight's line passes the support edge, and the block topples, at:

    u_c = w / 2

- This holds independent of g and of strength.
- Shmilovitz's slab of incipient fracture spacing and Glade's block-by-block undermining are this rule's model forms.

**Worked numbers [A].** L_c = √(T·h/(3ρg)) with the game's intact T, ρ 2 400–2 900 kg/m³, and h = 69 m (the home hard bed).

| Rock | L_c on Earth (m) |
|---|---:|
| Shale | 53 |
| Sandstone | 70 |
| Limestone | 74 |
| Marble | 78 |
| Granite | 94 |
| Basalt | 98 |
| Quartzite | 115 |

- On Mars multiply by 1.62; on the Moon by 2.46.
- If the rock-mass σ_t is a tenth of the intact value (as in Tokashiki & Aydan), multiply by 0.32.
- Against u_c = w/2 with w ≈ h (item 7), u_c ≈ 35 m. **The joints govern** unless a bed is massive (w > 2·L_c).

**Confidence.** The beam law and its comet use: [S]. The joint toppling: [S of the restatement]. u_c = w/2: [A] statics.

**For the game.**
- The hard bed's T and the body's g set L_c, which bounds how far it can overhang.
- The joint spacing sets the block that falls.
- At the 1 m volume, the overhang is min(w/2, L_c), and the fallen block is w × w × h_mech.
- At 16 m the face is a one-cell step.

---

## 7. Block size from joint and bed spacing; block weathering

**Joint spacing.**
- Bai & Pollard 2000 (*J. Struct. Geol.* 22, 43–57, doi:10.1016/S0191-8141(99)00137-6) [2]: opening joints saturate at a
  spacing-to-layer-thickness ratio of **0.8–1.2** (critical about 1.0). It comes from a finite-element stress transition
  and matches field ratios.
- Joints perpendicular to bedding make the face of a horizontal bed vertical.

**Block size.**
- Verdian, Sklar, Riebe & Moore 2021 (*Earth Surf. Dynam.* 9, 1073–1090, doi:10.5194/esurf-9-1073-2021) [S]: 15
  talus–cliff pairs in California.
  - The median fracture spacing runs from 10 mm (pillow basalt) to 390 mm (granitoid), more than 10-fold by lithology.
  - The median talus b-axis tracks it: about 1–2× the spacing at most sites (Table 2). The a-axis is about 2.5×.
  - The talus is slightly coarser than the latent blocks, because it inherits unexploited fractures.
  - The time to detach one particle layer is **T_P = F₅₀/E** (Eq. 2).
  - The latent fracture size survives where **T_R/T_P = H_W/F₅₀** is small (Eq. 3), with H_W the depth over which rock
    weathers before detachment.
- Anderson, Gasparini & Johnson 2023 (*Earth Surf. Dynam.* 11, 995–1011, doi:10.5194/esurf-11-995-2023) [S]: in
  horizontally interbedded carbonate and sandstone, the boulders' axes are bounded by the bed and fracture spacing. Thick
  carbonate beds shed larger boulders, which armour the channels and cut the steepness contrast.

**Block weathering.** There is no general law; every model uses site constants:
- Glade: a constant 1·10⁻⁵ m/yr for hard blocks, 100× slower than the soft rock [C];
- Shmilovitz: split-by-half at 10⁻⁴ per storm, fitted to dated surfaces [S];
- Ward: debris regolith production of 0.001–0.005 m/yr [C];
- Hales & Roering's frost-cracking window: the climatic driver, not a rate law [2].

**For the game.**
- The block side w is about the mechanical layer thickness, by Bai & Pollard.
- **The game's 20–80 m beds are formation units, not mechanical layers.** No law in hand sets the mechanical layering
  inside them; it was already registered as absent in `cliff_law_sources.md` §5.
- The block-breakdown rate is a calibration per rock and climate.

---

## 8. When a hard bed makes a cliff rather than a convex slope

**Perne, Covington, Thaler & Myre 2017** (*Earth Surf. Dynam.* 5, 85–100, doi:10.5194/esurf-5-85-2017) [S]. The equations,
with S_c the contact's slope (0 for horizontal beds):

    E₁/E₂ = (S₁ − S_c)/(S₂ − S_c)                       (Eq. 2: continuity, ANY erosion law)
    K_w·S_w^n / (K_s·S_s^n) = (S_w − S_c)/(S_s − S_c)    (Eq. 3: stream power)
    horizontal contact:  S_w/S_s = (K_w/K_s)^(1/(1−n))   (Eq. 5)
    a layer's mean rate:  E₁ = U·[H₁/H₂ + (K₁/K₂)(S₁/S₂)^n] / (1 + H₁/H₂)              (Eq. 8)
    against topographic steady state:  S₁,cont/S₁,topo = [(H₁/H₂ + (K₁/K₂)^(1/(1−n)))/(1 + H₁/H₂)]^(1/n)   (Eq. 9)

- On a horizontal contact, continuity means **equal horizontal retreat** E/S of both beds.
- With n = 1 continuity cannot hold.
- With n > 1 the hard bed stands steeper, by more than topographic steady state predicts.

**The game's rock pairs [A].** Using n = 2.2 and K ∝ T⁻²:

| Soft under hard | S_hard/S_soft, continuity | Topographic steady state | Soft slope above which the hard bed needs > 35° |
|---|---:|---:|---:|
| Shale / sandstone | 2.34 | 1.59 | 16.6° |
| Shale / limestone | 3.17 | 1.88 | 12.4° |
| Marble / quartzite | 3.56 | 2.00 | 11.1° |
| Shale / quartzite | 14.6 | 4.32 | 2.7° |
| Slate / granite | 1.45 | 1.22 | 25.8° |
| Andesite / basalt | 1.36 | 1.18 | 27.3° |
| Basalt / gabbro | 1.00 | 1.00 | never |
| Limestone / "hard" sandstone | 0.74 | 0.85 | never, by law (the hard draw is the weaker rock) |

**Other sources [2].**
- Forte, Yanites & Whipple 2016 (*ESPL* 41, 1736–1757, doi:10.1002/esp.3947): in CHILD with two units, the contrast, the
  order (hard over soft or the reverse) and the contact's orientation all matter. Steady state is unlikely in strongly
  contrasting horizontal-to-moderately-dipping layers, and hard rock can erode faster than uplift.
- Ward 2019 (*Lithosphere* 11, 697–707, doi:10.1130/L1056.1): strike valleys form below a threshold incision rate that
  scales with the spacing of the cliff-forming layers and a trigonometric function of dip. The adjustment time depends on
  dip and on how cliff retreat couples to escarpment height. How foot-slope incision couples to retreat by rock type is
  stated as open.

**No published single dimensionless number** was found that maps hard/soft erodibility, thickness and erosion rate to
"cliff against convex slope". The closest lawful test is the verdict's step (a) [A].

**For the game.** The game reads one K per province, so the hard and soft beds of a province cut alike, and continuity
can produce no contrast at all. **A per-bed K from the bed's own rock is the missing input.**

---

## Verdict: the most lawful chain from what the game holds

**(a) Where a hard bed stands as a cliff.**

1. On horizontal beds, continuity (Perne Eq. 2, valid for any erosion law) forces both beds to retreat at the same
   horizontal rate. The soft bed's rate is R = E_soft/S_soft, read from the solve's E and S per point.
2. The hard bed can keep pace by surface erosion only if E_hard(S)/S ≥ R at some slope it can hold, S ≤ S_max. Two
   bounds apply:
   - the soil's tan 35°;
   - Culmann's H_c(β) at the bed's height (`cliff_law_sources.md`).
3. Under the joint law the test is **(K_soft/K_hard)^(1/(n−1)) · S_soft > S_max**, with K ∝ T⁻² per bed (Sklar & Dietrich).
4. Where the test passes, the soft bed undercuts the hard bed, and the hard bed's retreat becomes **failure-limited**: it is
   a cliff.
5. The cliff stays exposed only where the debris is removed as fast as it is made (Shmilovitz 2024; the
   Schumm–Chorley–Carson–Kirkby budget). Otherwise Fisher–Lehmann buries it. The supply is R·h, bulked by c; the removal
   is block breakdown plus wash.

Every input except the breakdown rate is held: T per bed, n, S_soft, E, Q, Shields. **The game must read a per-bed K;
today K is per province.**

**(b) The cliff's height and angle.**
- **Height** = the hard bed's thickness h (20–80 m; 69 m on the home planet), less the talus height y_t, which the
  Fisher–Lehmann geometry gives as the cliff retreats.
- **Angle**: vertical, along joints perpendicular to the horizontal bedding.
- **A block falls** when the undercut u reaches **min(w/2, L_c)**:
  - w/2 is toppling on the joints, and is free of g and of strength;
  - L_c = √(σ_t·h/(3ρg)) is the cantilever of a massive bed, and is where g and the bed's T enter.
- The overhang is at most min(w/2, L_c). At 16 m it is a one-cell step; the 1 m volume draws it.

**(c) The talus apron's angle and extent.**
- **Angle** α is the debris' angle of repose, a material constant.
- **Extent** comes from Fisher–Lehmann (Eqs. 4–6) with h, α and c:
  - at burial the run is h·cot α, and the toe stands h·cot α/2 beyond the original foot (c = 0);
  - bulking (c > 0) buries the cliff with less recession.
- **Where removal keeps pace** there is no apron at repose. The slope below is Glade's blocky ramp: mean slope = the
  soil-transport slope + D/x_s, with blocks of size w that shrink over L_b = v̄_b·w/ẇ_b.
- Kirkby & Statham's rockfall momentum lowers and concaves the scree while the cliff is still tall. That is [2], with no
  usable formula.

**Earth calibrations only (each named, none a target).**
- The talus angle: 26–43° by rock (Piwowar and Stiny), ~35° typical (Carson), 33° and 40° in Shmilovitz.
- The talus bulking c, or porosity (0.2 in Shmilovitz).
- The intact T per rock (Sklar & Dietrich and the handbooks).
- The rock-mass σ_t reduction (250 kPa against intact for Ryukyu limestone; Kogure's and Siman-Tov's size effects).
- The joint-spacing-to-layer ratio 0.8–1.2 (Bai & Pollard).
- The block weathering rate (1·10⁻⁵ m/yr, Glade) and the fragmentation rate (10⁻⁴ per storm, Shmilovitz).
- n = 2.2 (Adams).
- Glade's soil constants (ẇ₀, H_w, k, h*).

**No law.**
- The mechanical layer thickness inside the game's 20–80 m beds, and therefore the joint spacing w and the block size.
- The block-breakdown rate as a function of rock and climate. Frost cracking gives a driver, not a rate.
- The rock-mass tensile strength from the intact one. A size effect is measured, but no general law.
- The storm-intensity statistic that Shmilovitz's exposure depends on (the game holds a mean climate).
- Ward's and LEMming's rockfall slope thresholds and spreading kernels, and Glade's release "drop" of 3 m. These are model
  knobs, to be replaced by u ≥ min(w/2, L_c).
- Glade & Anderson 2018's closed forms: not read, so unverified.

**g enters exactly twice:**
- in L_c ∝ g^(−1/2);
- weakly in α (Kleinhans' flights against Mars' dunes, unresolved).

Toppling, Fisher–Lehmann and continuity are free of g.
