# The thin layers' thickness (ruling B198, design Q2)

Read-only literature study, 2026-11-06, for `cliff_carve_design.md` §3 item 3 and §8 Q2. It follows
`layered_cliff_sources.md` §7 (Bai & Pollard, block size) and does not repeat it.

What the game holds, as read for this study:
- One bed thickness per body (`StrataTable::sediment_m`, 20–80 m; 69 m on the home planet), the spacing two beds (138 m).
- The province of a point (`strata::Province`) and its four rocks. FlatShelf: shale, limestone, sandstone, limestone.
  DeepSediment: shale, sandstone, sandstone, limestone. FoldedBelt: shale, slate, granite, quartzite.
- Each rock's intact tensile strength (`tensile_strength_mpa`, 3–15 MPa). No Young's modulus, Poisson's ratio or density
  per rock.
- The body's gravity `g` (the charter).
- NOT held: deposition or erosion rates at the bed scale, a fan position, a basin size, the strain a bed has seen.

**Marks.**
- **[S]** read at source (the full text).
- **[2]** secondary: an abstract, a search index's text of the paper, or another paper's restatement (named).
- **[A]** my arithmetic on the published numbers (scratchpad only, not the repo).

**Access.** Wiley, Elsevier, SEPM, AAPG and GeoScienceWorld full texts sit behind bot walls from this machine. Read in full:
Sylvester 2007 (the author's PDF), Straub et al. 2012 (the author's PDF), Ji 2023 (open access), Ruf et al. 1998 and Tan
et al. 2014 (Engelder's PDFs). Rothman & Grotzinger 1995's open PDF is a scan without text, so only its abstract was read.

---

## 1. The statistical laws of bed thickness

Four families have been proposed: truncated Gaussian, lognormal, exponential and power law (Sylvester 2007 [S]).

### 1.1 Power law (turbidites)

- **Form** (Sylvester 2007, eqs 1–3 [S]): the exceedance is `P[X ≥ x] = (m/x)^b`, and the density is `∝ x^−(b+1)`. Here `m` is
  the minimum (location) thickness and `b` the exponent. Both must be positive.
- **Rothman, Grotzinger & Flemings 1994**, *J. Sed. Res.* A64(1), 59–67 [2: the abstract and the 1994 AAPG abstract].
  - Turbidites with little erosional truncation or amalgamation should follow a power law with `B ≈ 1`.
  - The data: Kingston Peak Formation outcrops (Neoproterozoic, a glacial rift basin) and Tertiary fore-arc well
    microscanners. Both give `1.1 < B < 1.4` for `h` from centimetres to metres, above a small-`h` cutoff.
  - The authors called the power law "generic" only tentatively, and linked it to self-organised criticality.
- **Rothman & Grotzinger 1995**, *Nonlin. Proc. Geophys.* 2, 178–185, doi:10.5194/npg-2-178-1995 [2: the abstract].
  - Fits hold over 1.5–2 orders of magnitude.
  - `B` varies from deposit to deposit, from about 1/2 to 2.
  - In one deposit `B` doubles past a critical thickness. They attribute this to the basin's geometry and the flow's rheology.
  - The power law's origin is left open.
- **Malinverno 1997**, *Basin Res.* 9(4), doi:10.1046/j.1365-2117.1997.00044.x [2: restated in Sylvester [S]; the Greek
  letters lost in the PDF's text are rebuilt [A] by deriving the formula again].
  - Beds are discs. The volume exponent is `γ`, the length–thickness law is `l = a·h^c`, and `d` describes how the
    depocentres are spread about the sampling line.
  - The thickness exponent is `β = γ + c(2γ − d)`.
  - Small beds spread over the basin (`d = 2`): `β_small = γ(1+2c) − 2c`.
  - Beds wider than the basin's radius (`d = 0`): `β_large = γ(1+2c)`.
  - Fully ponded beds: slope `γ`.
  - The thickness exponent alone cannot give the volume distribution.
- **Carlson & Grotzinger 2001**, *Sedimentology* 48(6), 1331–1351 [2: the abstract and the 1997 AAPG abstract].
  - A power-law input is "filtered" by erosion and amalgamation.
  - Lower-fan sheet flows keep the power law. Mid- and upper-fan channelised settings lack thin beds.
  - The 1997 abstract states this. I could not confirm the 2001 text says the same.
- **Sylvester's critique** [S].
  - Exceedance plots with least squares and R² are the wrong test. Use maximum likelihood, then Kolmogorov–Smirnov or χ²
    with simulated critical values.
  - The upper Tarcău Sandstone looks like `b = 1.08` (R² 0.964). That model needs about 70 % of the beds under 3 cm, about
    3 000 unmeasured beds. Both tests reject the power law.
  - Most published turbidite plots are "segmented", and only three fit a single power law. A segmented power law needs
    Malinverno's confinement. Its segments show only within under 20 % of the basin's area. The ponded third segment is
    never reported.
  - Verdict: the power law is "the exception rather than the rule".

### 1.2 Lognormal and the lognormal mixture (turbidites)

- **Talling 2001**, *Sedimentology* 48(6), 1297–1329, doi:10.1046/j.1365-3091.2001.00423.x [2: via Sylvester [S]].
  - Turbidites of one basal grain-size class are lognormal.
  - A whole succession is a mixture of lognormals, and the mixture plots as a "segmented power law".
  - The bimodality is dilute against dense suspensions (Lowe's low- and high-density currents).
- **Sylvester 2007**, *Sedimentology* 54, 847–870, doi:10.1111/j.1365-3091.2007.00863.x [S]. Two lognormals fitted by
  expectation–maximisation, his Fig. 14. The mean is geometric; σ is the standard deviation of log₁₀ thickness.

| Succession | Setting | Thin component | Thick component | Thick share |
|---|---|---|---|---|
| Tarcău Sst (Palaeocene–Eocene, Romania), n 1817 | channel–levée | 6.4 cm, σ 0.236 (n 1259) | 58.1 cm, σ 0.454 (n 551) | 0.30 [A] |
| Marnoso-Arenacea (Miocene, Italy; Talling's data), n 1529 | basin plain | 10.5 cm, σ 0.425 (n 1148) | 80.0 cm, σ 0.206 (n 381) | 0.25 [A] |

  - The thin component is about the beds that start at Bouma Tc/Td; the thick one about those that start at Ta/Tb.
  - The two split at about 30 cm in both successions. The segmented-power-law reading puts the split at 200 cm.
  - Erosion takes about 20–30 % of a bed (truncated Ta beds 75 cm against 100 cm untruncated) and keeps the lognormal form.
  - On the levée the thin component is narrow. On the basin plain the thick component is narrow.
  - The mixture passes χ² (p 0.12–0.14); the power law fails it, deviating about 5× more.
- **Pantopoulos et al. 2018** (Grès d'Annot confined mini-basins) [2: the abstract]: a multi-modal lognormal fits best, with
  some power-law and exponential thick-bed tails.

### 1.3 Exponential (reworked deposits and shelf carbonates)

- **Kolmogorov 1951** [2: via Straub 2012 [S]].
  - Preserved beds are what survives a sequence of depositional and erosional increments:
    `f(D_st) = f(δh_e)/K_c`, the increments' distribution cut at zero.
  - `K_c` is the long-term fraction preserved.
  - With exponential increments the beds are exponential (Dacey 1979). Kolmogorov's truncated Gaussian can also lead to an
    exponential (Muto 1995, via Sylvester).
- **Drummond & Wilkinson 1996**, *J. Geol.* 104(1), 1–18 [2: the abstract's text].
  - Most of a population of sedimentary units has frequency rising exponentially as thickness falls.
  - Only the thinnest classes fall short; Sylvester reads this as measurement bias.
  - "nth-order cycles" may be arbitrary cuts of a continuum.
- **Wilkinson et al. 1999**, "Poisson processes of carbonate accumulation on Paleozoic and Holocene platforms", *J. Sed. Res.*
  69(2), 338–350 [2: a search index's text of the paper].
  - Lithologic unit thicknesses are exponential, and the unit tops fall at random.
  - The Cambro-Ordovician example has 630 unit tops in 303.7 m, so the **mean is 0.48 m** [A].
  - The distributions look independent of facies.
  - Diedrich & Wilkinson 1999 (*J. Geol.*, Helderberg Group) find the same.
- **Order is rare.**
  - Wilkinson, Drummond, Rothman & Diedrich 1997, *J. Sed. Res.* 67(6), 1068–1082 [2]: by Markov tests, metre-scale cycles
    in peritidal carbonates are "relatively uncommon".
  - Burgess 2016, *J. Sed. Res.* 86(3), 148–167, doi:10.2110/jsr.2016.10 [2]: four outcrops, none with a thickness trend.
- **Straub, Ganti, Paola & Foufoula-Georgiou 2012**, *JGR* 117, F02003, doi:10.1029/2011JF002034 [S]: why the exponential
  prevails.
  - In experiment DB-03 the beds are exponential with a mean of 8.3 mm, although the increments are heavy-tailed (truncated
    Pareto, tail index about 3).
  - 1-D models with Laplace or double-Pareto increments (tail index down to 1.5) give exponential beds too.
  - The cause: increments symmetric between deposition and erosion, plus the additive stratigraphic filter.
  - Their Table 1: symmetric increments give thin-tailed beds. Where erosion is absent (e.g. a distal end), the beds are "a
    faithful record of the events". They are heavy-tailed if the events are (Rothman 1994 named as that case).
  - The mean bed `⟨D_st⟩/⟨δh_i⟩` is a function of `F = IQR/⟨δh_i⟩`. It has a minimum of about 7 at `F ≈ 1.4` and rises
    with slope about 1.4 beyond.
  - A truncation of the increments at the channel depth thins the tails further.
- **Paola & Borgman 1991**, *Sedimentology* 38(4), 553–565, doi:10.1111/j.1365-3091.1991.tb01008.x [2: the abstract and the
  1990 abstract].
  - Sets cut from random topography at zero net deposition: mean set `0.8225 β` for bedforms and `1.645 β` for river
    channels.
  - `β` is the breadth of the topographic-height tail.

### 1.4 A universal form?

None. Straub 2012 [S] gives the clearest rule:
- **Reworked (cut-and-fill) records** give an exponential, whatever the increments' tails.
- **Erosion-free event records** keep the events' own distribution. For turbidite basin plains that is a lognormal mixture,
  rarely a power law.

---

## 2. What bed thickness reads, and which law fits which province

- **Event size and confinement (turbidites).**
  - Malinverno's `β` reads the volume exponent, the length–thickness law, the sampling place and the basin's size (§1.1).
  - Thickness falls from proximal to distal (Talling et al. 2007, via Sylvester).
  - It differs by element: channel, levée, lobe, basin plain (Carlson & Grotzinger; Sylvester).
- **Event frequency.**
  - Clare et al. 2014, *Geology* 42(3), 263–266, doi:10.1130/G35160.1 [2: the abstract]: large (> 0.1 km³)
    landslide-triggered flows recur at random in time (Poisson) on three basin plains; sea level does not dominate.
  - So [A]: the hemipelagic mud between two such events is the hemipelagic rate times an exponential interval, and is
    exponential too.
- **Channel depth (roughness).**
  - Straub et al. 2009, *J. Sed. Res.* 79, 673–688, doi:10.2110/jsr.2009.070 [2]: six basins collapse onto one
    compensation curve (κ ≈ 0.75) once the averaging window is scaled by the mean channel depth.
  - Wang, Straub & Hajek 2011, *Geology* 39(9), 811–814 [2]: the compensation time is about the maximum roughness divided by
    the long-term aggradation rate.
- **Accommodation (carbonate platforms).**
  - Fischer plots read a cycle's thickness as the accommodation it was given: subsidence plus eustasy [2: search summaries].
  - Modelling puts peritidal cycles under accommodation control and subtidal ones under sedimentation-rate control [2].
  - Wilkinson's tests (§1.3) find the thicknesses Poisson and ordered cycles rare.

| Province (game rocks) | Earth analogue | Form | Parameters (Earth calibrations) | A law for the parameters? |
|---|---|---|---|---|
| FlatShelf (shale, limestone, sandstone, limestone) | platform and peritidal carbonates | exponential (random unit tops) | mean unit 0.48 m (Wilkinson et al. 1999) | none held (§Verdict) |
| DeepSediment (shale, sandstone ×2, limestone) | basin-plain and fan turbidites | two-lognormal mixture; rarely a power law with B ≈ 1 | Marnoso basin plain (table §1.2) | none held |
| FoldedBelt (shale, slate, granite, quartzite) | deformed flysch or platform | the protolith's | — | no law of its own; slate's cleavage not researched |
| CrystallineBasement, RiftBasalt | not sedimentary | — | — | see the end |

---

## 3. Mechanical layers and joint spacing

### 3.1 Mechanical layer against depositional bed

- **Laubach, Olson & Gross 2009**, *AAPG Bull.* 93(11), 1413–1426 [2: the abstract].
  - Mechanical units are set by tensile strength, stiffness, brittleness and fracture mechanics.
  - Fracture-stratigraphic units are set by the fractures actually seen.
  - The two need not match, and the mechanical units change with diagenesis.
  - Shackleton, Cooke & Sussman [2: the 2003 abstract]: older joints stop at bed contacts; younger ones cross several beds
    once the contacts grew cohesive.
- **Ruf, Rust & Engelder 1998**, *Tectonophysics* 295, 245–257 [S].
  - The mechanical-layer thickness is the distance between two parallel mechanical boundaries, usually the bed.
  - Earlier joints become boundaries too: cross joints abut the systematic set at about that set's spacing (Gross 1993).
  - For the design's two sets: the second set's spacing is about the first's.
- **Narr & Suppe 1991**, *JSG* 13(9), 1037–1048, doi:10.1016/0191-8141(91)90055-N [2: the abstract].
  - Pliable mudstones carry no regular joints, but they bound the jointed cohesive layers.
  - In the Monterey Formation, thickness over spacing is about 1.3.
- **Underwood, Cooke, Simo & Muldoon 2003**, *AAPG Bull.* 87(1), 121–142 [2: the abstract and conference abstracts].
  - An interface's properties decide where fractures stop. The mechanical unit's thickness decides their density.
  - **63 % of the cycle-bounding mud horizons** (Silurian dolomite, inner-middle and middle shelf) are mechanical interfaces.
  - A stochastic prediction of the mechanical units from the sedimentary ones errs 13–33 %. That is far better than taking
    every horizon as an interface.
  - The massive facies, with no weak interfaces, carries longer and wider-spaced fractures.
  - Cooke & Underwood 2001 (*JSG* 23, 223–238) [2]: fractures stop at an interface by its slip and opening.
- **Ladeira & Price 1981**, *JSG* 3, 179–183, doi:10.1016/0191-8141(81)90013-4 [2: via Ji's Table 1].
  - Their flysch data split by shale interlayer thickness (< 5 cm against > 5 cm), and each group gives its own curve.
  - So the parting's thickness matters, but no threshold law is given.
- **The merge, as arithmetic** [A]. A mechanical layer is a run of depositional layers whose shared boundaries are not
  mechanical. Suppose:
  - the depositional boundaries are Poisson (exponential beds);
  - each boundary is mechanical, independently, with probability `p`.
  Then the mechanical boundaries are Poisson at rate `p·λ` (the thinning theorem). The mechanical layers are exponential with
  mean `h̄/p`. For FlatShelf: 0.48 / 0.63 = **0.77 m**.

### 3.2 Joint spacing against layer thickness

- **Bai & Pollard 2000**, *JSG* 22, 43–57, doi:10.1016/S0191-8141(99)00137-6 [2: the abstract].
  - The critical spacing over thickness is about 1.0 (0.8–1.2 over representative constants and overburden). Below it, the
    stress between joints turns compressive.
  - It rises with the layer's stiffness relative to its neighbours, with the layer's Poisson's ratio and with depth.
  - It falls with the neighbours' Poisson's ratio.
  - It does not depend on strain. This is "Type 1" saturation: spacing stops falling as strain grows.
- **The ratio is not a constant.**
  - Gross 1993 defines the fracture spacing ratio FSR = `t/s`.
  - Ji 2023 [S], eq. 2: `t/s = (b + t)/a`, which rises linearly with `t`.
  - The linear law `s ∝ t` is documented in beds of `t ≲ 0.5 m` (Ji 2023's list: Ladeira & Price, Narr & Suppe, Gross,
    Ji & Saruwatari).
  - Hobbs' 1967 linear law needs incompetent neighbours exactly `2t` thick, which Ji calls unrealistic.
- **Thick layers saturate.** Ji 2023, *J. Rock Mech. Geotech. Eng.* 15, 1924–1930, doi:10.1016/j.jrmge.2022.11.003 [S].
  - The law is `s = a·t/(b + t)` (the Michaelis–Menten form, "Type 2" saturation).
  - `a` is the maximum median spacing, "the largest average size of a monolith". `b` is the thickness at which `s = a/2`.
  - The fits: 391 sandstone layers at 16 localities. `a` 0.22–7.5 m, `b` 0.53–6.9 m.
  - `a/b` runs 0.17–1.82 (mean 1.04, median 0.99, sd 0.51), and the regression gives `a ≈ 0.98 b` (R² 0.88).
- **`a` by law.** Souffaché & Angelier 1989, *C. R. Acad. Sci.* 308 II, 1385–1390 (French; restated by Ji [S]; the
  original unread). From the balance of elastic and rupture energy: **`a = 2π C² / (ν ρ g E)`**.
  - `C` is the tensile strength, `ν` Poisson's ratio, `ρ` the density, `E` Young's modulus and `g` gravity.
  - Ji back-computes `C` = 2.7–15.7 MPa (mean 8) from the fitted `a`. He uses sandstone's `ν` 0.143, `E` 58.5 GPa and `ρ`
    2 530 kg/m³ at 100 MPa confinement. The values match laboratory strengths.
  - Check [A]: `C` 5.5 MPa gives `a` 0.92 m (Ji's Taiwan row: 0.904 m).
  - `b` has its own solution, but it reads the pore pressure, the depth and the residual stress, none of them held.
- **Competing explanations of Type 2** (all via Ji 2023 [S]):
  - hydraulic fracturing (Ladeira & Price 1981);
  - the `t/s ≈ 2` stress transition (Chemenda et al. 2021, *JGR* 126, e2020JB020656);
  - a size-dependent strength (Ji, Li & Marcotte 2021, *JSG* 150, 104413): `s = (C₀/2τ)·t^(1−1/k)`, with `k` the Weibull
    modulus, fitted on beds 0–8 m.
- **The scatter along a layer.**
  - Tan, Johnston & Engelder 2014, *AAPG Bull.* 98(11), 2347–2364, doi:10.1306/06231413113 [S]:
    - Infilling is a nonhomogeneous Poisson process, and the spacing is gamma-distributed.
    - Without stress shadows the gamma is exponential (shape 1). It grows more symmetric as the joints saturate, so the shape
      measures saturation.
    - Bending joints in folds are better saturated than natural hydraulic fractures.
    - Spacing scales with thickness in bedded rock, not in gas shale.
  - Ruf et al. 1998 [S]: the spacing is lognormal in rock without mechanical boundaries (granite) and more peaked in layered
    rock.
  - Narr & Suppe [2]: spacing over its median is lognormal.

---

## 4. The bounds

- **Power law: both ends are needed.**
  - The lower end is the location `m`, a measurement: where the data leave the line, 3 cm in the upper Tarcău, whose thinnest
    measured bed is 1 cm (Sylvester [S]). Erosion and amalgamation shape it (Carlson & Grotzinger [2]).
  - With `B ≤ 1` the mean diverges without an upper end. Below 1, a few beds hold most of the sand (Malinverno [2]).
  - The upper end is a geometric law in Malinverno's model: a bed wider than the basin is ponded, its thickness the volume
    over the floor's area. That law needs the largest flow volume and the basin's area; the game holds neither.
  - Earth's largest: the Contessa megabed (Marnoso-Arenacea), basin-wide, 12–15 m thick, at least 35 km³ (2018 AAPG ACE
    abstract) [2].
- **Lognormal mixture: no cutoff is needed**, and the tails are thin. Marnoso's 95 % ranges [A]: thin 1.5–72 cm, thick
  32–203 cm.
- **Exponential: no cutoff is needed** (a finite mean, the mode at zero). In the game the formation bed truncates it from
  above. FlatShelf at mean 0.77 m [A]:
  - about 90 mechanical layers in a 69 m bed, the thickest expected at 3.9 m;
  - 28 % of the layers under 0.25 m and 73 % under 1 m, which is under the carve's 1 m cell.
  - The thinnest drawn layer is a drawing bound (the cell), not a geological one. Merging layers below it is also what field
    logging does with beds it cannot resolve.
- **Mechanical layers.**
  - The thinnest is set by which partings are mechanical; no threshold law exists (Ladeira & Price's 5 cm is a grouping).
  - The joint spacing is bounded above by `a`, by the law of §3.2, which reads `g`.

---

## Verdict

**The most lawful drawing per province, from what the game holds.**
1. **Depositional thin layers** inside a face bed:
   - FlatShelf: Poisson boundaries, i.e. exponential thicknesses, each layer a T9 draw by (bed, layer index). The FORM is a
     law for reworked and platform deposits (Kolmogorov; Drummond & Wilkinson; Straub et al. 2012).
   - DeepSediment: the event-bed form, a two-lognormal mixture (Talling; Sylvester), with the mud caps as the weak partings.
2. **Mechanical layers.**
   - FlatShelf: Poisson thinning. Each boundary is mechanical with probability `p`, so the mechanical thickness is
     exponential with mean `h̄/p`. The arithmetic is exact.
   - DeepSediment: each sandstone bed under its mud is one mechanical layer (Narr & Suppe). Amalgamation merges beds.
3. **Joints.** Use `s = a·t/(b + t)` with `b = a` (Ji's regression), i.e. **`s = a·t/(a + t)`** [A]:
   - In thin layers it is Bai & Pollard's ratio of about 1. In thick layers it saturates at `a`.
   - `a = 2πC²/(νρgE)` reads the game's tensile strength and the body's `g`.
   - This also changes Q2's interim of one layer per bed: a 69 m layer is jointed at about `a`, about 0.9 m for a 5.5 MPa
     sandstone on Earth [A], not 55–83 m. Ji's fits cover beds up to about 8 m, so 69 m is an extrapolation.
4. **The joints' scatter**: a gamma with a named shape (Tan 2014), as a named scatter around the computed `s`; or none (the
   design's regular families).

**Earth calibrations only (each named, never a target).**
- FlatShelf's mean depositional unit: 0.48 m (a Cambro-Ordovician platform; Wilkinson et al. 1999).
- The mechanical-interface probability: 0.63 (Silurian dolomite; Underwood et al. 2003).
- DeepSediment's mixture: the Marnoso-Arenacea basin plain, 10.5 cm (σ 0.425) and 80 cm (σ 0.206), thick share 0.25
  (Talling's data, Sylvester's fit). Tarcău's channel–levée values are the alternative.
- `b = 0.98 a` (16 sandstone terrains; Ji 2023).
- `E`, `ν`, `ρ` per rock: handbook values. Ji's sandstone: 58.5 GPa, 0.143, 2 530 kg/m³ at 100 MPa. These are new per-rock
  constants. Ji's fits are sandstone only, so limestone and quartzite have no `a` fit on Earth.
- Bai & Pollard's 0.8–1.2: it becomes the thin-layer limit of the law above.

**No law.**
- **The mean depositional layer thickness from the body's facts.**
  - The law that exists (Straub 2012: `⟨D⟩/⟨δh⟩ = f(IQR/⟨δh⟩)`) needs the surface's elevation-increment statistics.
  - The accommodation route needs a sedimentation rate per cycle, and orderly cycles, which Wilkinson's tests find rare.
  - The game holds neither.
- **The interface probability `p`.** It depends on the parting's thickness, the friction and the diagenesis (Cooke &
  Underwood; Laubach; Shackleton).
- **The turbidite parameters and their ponded upper end.** They need the fan position (channel–levée or basin plain), the
  flow volumes and the basin size.
- **The rest of Type 2 saturation.**
  - `b` has no law the game can read.
  - The mechanism is disputed.
  - The `g` in `a` is untested: Earth gives one `g`.
- **The strain each bed has seen**, which decides whether its joints saturate. Folds saturate more (Tan 2014, qualitative).
- **Not researched here:**
  - FoldedBelt's own layering (cleavage);
  - CrystallineBasement's sheeting joints (Martel 2006, *GRL*, doi:10.1029/2005GL024710, [2]: tension where the surface
    stress times the curvature exceeds `ρg·cos β`);
  - RiftBasalt's flows and columns (Goehring, Mahadevan & Morris 2009, *PNAS* 106, 387–392,
    doi:10.1073/pnas.0805132106, [2]).

**A consequence for the design.** At the 1 m carve most layers are smaller than a cell:
- 73 % of FlatShelf's mechanical layers are under 1 m.
- The turbidite mixture's mean bed is 35 cm [A].

The faces would show only the thick tail unless thin layers are merged to the cell. That merge is a drawing choice for the
owner.

---

## Sources

- Sylvester 2007 [S]: `https://zsylvester.github.io/img/bed_thicknesses.pdf`
- Straub et al. 2012 [S]: `https://www2.tulane.edu/~kmstraub/Publications/Straub_etal_2012.pdf`
- Ji 2023 [S]: `https://publications.polymtl.ca/55425/1/2022_Ji_Relationship_between_fracture_spacing_bed.pdf`
- Ruf et al. 1998 [S]: `https://personal.ems.psu.edu/~jte2/references/link120.pdf`
- Tan et al. 2014 [S]: `https://personal.ems.psu.edu/~jte2/references/link165.pdf`
- Rothman & Grotzinger 1995 [2]: `https://npg.copernicus.org/articles/2/178/1995/`
- Carlson & Grotzinger 2001 [2]: `https://repository.geologyscience.ru/items/adaa8b34-aa10-43da-b278-b28643846f68/full`
- Straub et al. 2009, Paola & Borgman 1991 [2]: `https://experts.umn.edu/` records
- Underwood et al. 2003, Laubach et al. 2009, Tan et al. 2014 [2]: `https://archives.datapages.com/` abstracts
- The other [2] items: their abstracts as found by search, or their restatements in the [S] papers as named.
