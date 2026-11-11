# The rock that reaches the sea: shelf, slope and deep-sea deposition, sources (ruling B223, law 4)

A read-only literature study. Scope (B223 Q1, law 4, "the to-sea rock laid on the shelves"): where and how the rock the
rivers carry to the sea is laid on the continental shelf and slope at margin scale (hundreds of km, Myr to Gyr), how much
passes on to the deep sea, which law can run on the macro solve's 8 km nodes, and the readings a bench can be checked
against. The other three accommodation laws (thermal sag, rift and margin subsidence, foreland flexure) are in
`cover_and_basement_sources.md` §2 and §2.7 and are not repeated. Lake shores and deltas at the fine levels are in
`2026-10-19/lake_shore_laws_design.md`.

**Marks.** [S] = I read the full text, or the passage quoted (PDF text extracted and searched, or a page read through the
fetch tool, noted where so). [2] = an abstract, a catalogue record, a course handout or another source's restatement
(named). [A] = my arithmetic, with its inputs. [M] = from memory, not checked against a source this session. Every Earth
number below is a **reading** or a **named calibration**, never a target (B38).

**Behind bot walls or unreadable this session:** Kenyon & Turcotte 1985, Jordan & Flemings 1991, Rivenæs 1992, Swenson et
al. 2000 and 2005, Pirmez et al. 1998, Friedrichs & Wright 2004, Wright & Friedrichs 2006, Driscoll & Karner 1999, Walsh &
Nittrouer 2009 (not used), Harris et al. 2014, Goodbred & Kuehl 1999, Milliman & Syvitski 1992, Syvitski et al. 2005,
Burgess & Hovius 1998, Covault & Graham 2010, Steckler et al. 1999 (Wiley, Elsevier and GSW paywalls; core.ac.uk and HAL
refuse scripted fetches). Yuan et al.
2019 (the HAL record's abstract has its numbers stripped; the full text needs a login). Each of these is used only at [2]
or [M]. **The numbers that must be read before the bench uses them:** Kenyon & Turcotte's fitted delta-front coefficients
and Yuan et al.'s best-fit marine coefficients (§2.1, §2.5).

---

## 0. The answer in brief

1. **The law family is slope-driven diffusion of the sea floor, with a diffusivity that falls with water depth.** The
   flux is proportional to the bed slope; the rock that reaches a river mouth is the source. This is Kenyon & Turcotte's
   delta front (1985), Jordan & Flemings' marine diffusion (1991), Kaufman et al.'s depth-dependent form (1991), Rivenæs
   (1992), STRATA (Flemings & Grotzinger 1996) and the coupled implicit O(N) marine method of FastScape (Yuan et al. 2019).
   A depth-dependent diffusivity is what makes a flat shelf, a shelf break and a steeper slope out of one equation
   (Kaufman et al. [S]; Flemings & Grotzinger [S]).
2. **The depth function has a physical law behind it.** Kaufman et al. justify it by Airy wave theory: wave energy at the
   bed decays with depth [S]. Friedrichs & Wright's wave-supported gravity flow (2004) makes it quantitative: a
   critical-Richardson closure (`Ri_c = 1/4`) and a drag balance give a flux `∝ u_b³ · slope`, so the diffusivity is
   `Ri_c² · u_b(h)³ / (c_d · s · g)` with `u_b` the wave's orbital velocity at the bed (Friedrichs' 2009 slides [S]; the
   diffusive form is my derivation [A]). It reads the body's gravity, fluid and waves; its constants are a stability
   number and a drag coefficient. Below the waves' reach a depth-independent bulk transport (creep and landslides,
   Kenyon & Turcotte) carries the rock down the slope.
3. **The shelf break's depth on Earth is not a pure law reading.** Earth's breaks sit at ~140 m on average (20–550 m) and
   carry the ice-age lowstands. The game's sea is a fixed water volume and never falls. A law will put its rollover where
   the waves stop moving the rock: 6–60 m for modern subaqueous deltas (Patruno et al. 2015 [S]); 60–130 m for the New
   Jersey Miocene shelf edges, which formed with their shorelines landward of them (Steckler et al. 1999 [2]).
4. **How much reaches the deep sea is an output, not an input.** The shelf keeps only the room between its floor and the
   waves' equilibrium profile, renewed by subsidence. The rest progrades the slope and spreads to the rise. Readings:
   Holocene budgets keep 20–80 % near the coast; over >1 Myr the slope and basin floor hold about two thirds to 80 % of a
   supply-dominated margin's marine rock (Carvajal et al. 2009 [S]).
5. **The 8 km solve can carry it.** Shelves are 4–11 nodes wide, slopes 4–6 nodes [A]. The inputs exist or are
   bookkeeping: the water depth, the floor's slope and the rock at each river mouth (computed in the deposit walk, only
   summed today). Missing: the storm waves at the coast (the climate holds mean winds only), and the per-mouth rock array.
6. **Two consequences the bench must measure first:** (a) the running sea rises as rock displaces water (the generator-25
   bench summed 6.1–6.5 × 10⁸ km³ to the sea; spread with Airy sinking that is ~0.6 km of sea [A]); Earth removes its trench
   rock by subduction (~1.65 km³/yr [2]); the game has no such sink. (b) The rebound loads every rock change at
   `ρ_crust/ρ_mantle` = 0.848; a load that replaces water sinks by `(ρ_s − ρ_w)/(ρ_m − ρ_w)` = 0.56–0.65 [A].
7. **A body with no water** has no ocean nodes and no source: the law lays nothing, with no switch. A body with a sea and
   no air has no waves: the wave term is zero and the delta front is Kenyon & Turcotte's bulk transport alone (a
   Gilbert-type front).

---

## 1. What the game holds (grounding only)

| Quantity a shelf law needs | Where it is | Ships to clients? |
|---|---|---|
| Rock reaching the sea | `walk_step` books the volume at each tree's end on an `ocean` node into `DepositReport::to_sea`; the pass on over a full body's spill also books there (`pass_on`). A SUM only, laid nowhere (`solve.rs` ~2343, ~2393) | no |
| Which node is a river's mouth | the ocean nodes are the routing's seeds (receiver `NO_NODE`), so a tree ends on its first sea node | no |
| Water depth | `sea_z − z` on `ocean` nodes; the sea re-solved every pass over the connected ocean from the fixed water volume (`sea_level_connected_on`, B69) | the rows' height, yes |
| Floor slope | `z` and the lattice chords (`chord_m`) | no |
| Isostasy of a rock change | `pending` (cuts add, every deposit subtracts) → `rebound` at `CONTINENTAL_CRUST_DENSITY / MANTLE_DENSITY` = 2 800 / 3 300 over a block near the flexural parameter | no |
| Waves | `coast_band`: Earth's 10 m storm wave scaled by air density and gravity (`EARTH_STORM_WAVE_M`, a named calibration; no period) | no |
| Wind | `Climate::upwind` (direction slot) per node; the speed per 2° climate cell inside the seasons chain (`SeasonWinds`, the last call's reading) | the season's wind per cell (B156) |
| Grain at a mouth | none at 8 km; the 128 m lakes' deltas read the Shields competence (`l1::delta_fans`) | no |
| Province | `FlatShelf` (continental crust under its sea) and `DeepSediment` by crust, not by deposit (`strata.rs`) | yes |
| Solver pattern | the sweep is implicit (Braun & Willett) by river basin on all cores, same bytes on any core count (B64, B72) | — |

**A reading of the game itself** (`2026-10-04/phase2_census.txt` item 5, generator 25, the bench copy's rock meter):
summed over the history, the rivers cut 754–780 × 10¹⁵ m³ and sent **611–648 × 10¹⁵ m³ (6.1–6.5 × 10⁸ km³) to the sea**,
81–83 % of all the rock cut, on the coarse / fine axis [S, repo]. That was before B54's cure, when a further 112–126 ×
10¹⁵ m³ vanished past full hollows' spills; today's generator moves all of these numbers. Their size is the point: law 4
governs most of the rock the planet has ever eroded.

---

## 2. Q1: The laws that lay river rock on shelf and slope

### 2.1 Slope-driven diffusion of a delta front: Kenyon & Turcotte 1985

- **Law** [2: GSW abstract; the equations through a University of Victoria course lecture that quotes the paper]:
  continuity `∂h/∂t = −∂S/∂x`, flux `S = −K ∂h/∂x`, with `K = C + D` the sum of a creep and a landslide coefficient;
  so `∂h/∂t = K ∂²h/∂x²`.
  - For steady progradation at `u₀` into a basin `h₀` deep, in a frame moving with the front:
    `h = h₀ · exp(−(x − u₀t)·u₀/K)`. The supply per unit width is `Q = h₀·u₀`, so the front's steepest slope is
    `Q/K` [2, lecture; A].
  - The abstract: the profile is exponential, "in which the maximum slope is controlled by the sediment supply to the
    delta, the rate of sediment transport on the delta front slope, and the depth of the receiving basin". Applied to
    the Fraser, Mississippi and Rhine (Lake Constance) deltas. "The derived sediment-transport coefficients are found to
    be much higher than those for subaerial hillslopes." The deltas "adjust quickly to changes in sediment supply" [2].
  - Its premise: bulk movement (creep, landslides) on the subaqueous front, not grains at the angle of repose: "in
    landforms governed by bulk sediment movement, slope is variable and adjusts to produce the rate of transport
    necessary to accommodate a given supply" [2, quoted in the lecture].
- **Its coefficients were not read.** Flemings & Jordan 1990 [S]: "We simulate fluvial transport using a transport
  coefficient of 10000 m2/yr, which is of the order of diffusivities used to describe fluvial and deltaic mass transport
  (Begin et al., 1981; Kenyon and Turcotte, 1985)." That puts Kenyon & Turcotte's numbers near 10⁴ m²/yr [2, through
  Flemings & Jordan].
- [A] **A margin-scale calibration by the same relation.** On the New Jersey margin the supply per unit width rose from
  1.5 m²/yr (Oligocene) to 5 (Early Miocene) and 10–40 m²/yr (Middle Miocene) (Steckler et al. 1999, through Carvajal
  et al. 2009 [S]). The NJ–Maryland regional slope is 2.5° (Pratson & Haxby 1996 [2]). `K = Q / S` gives
  **34–916 m²/yr**. Weak: the slope is today's, the supplies are the Tertiary's.
- [A] The front's e-folding length `K/u₀` for K 200–900 m²/yr and progradation 1–17 km/Myr is 12–900 km; at K 500 and
  5 km/Myr it is 100 km, the width of a continental slope and rise.

### 2.2 Marine against non-marine diffusion: Jordan & Flemings 1991, STRATA

- Jordan & Flemings 1991 [2: abstract]: "sediment transport is approximated by slope-controlled diffusion; nonmarine
  transport is treated as more efficient diffusion than marine transport." Coupled to passive-margin and foreland
  subsidence; the phase of sequences against sea level "depends on subsidence, sediment flux, efficiency of sediment
  transport, and period and amplitude of sea level".
- STRATA (Flemings & Grotzinger 1996 [S]): the depositional surface "has a flat 'shelf' on the landward (left) side which
  merges with a steeper 'slope' on the basinward (right) side. This geometry is simulated by varying the diffusion
  constant (K) so that it decreases as a function of water depth; this approximates the more efficient sediment
  transport found in the fluvial and shallow marine environment relative to that in the deeper marine environment. …
  The boundary between the shelf and slope is referred to as the shelf break." Its parameter table is an image, not read.
- Carlson, Flemings & Grotzinger 1994 [2: AAPG abstract]: "non-marine diffusion constants were damped exponentially to the
  marine diffusion constants based on water depth". So the two-coefficient form is
  `D(h) = D_m + (D_s − D_m)·exp(−h/h_w)`.

### 2.3 Depth-dependent diffusion: Kaufman, Grotzinger & McCormick 1991

Read at the Kansas Geological Survey (Bulletin 233, 489–508) [S]:
- Equation 1: `∂h/∂t = ∂/∂x (D ∂h/∂x)`. Equation 3: `D = C₀ exp(−C₁W)`, "where … W is water depth, C₀ is the diffusion
  constant at sea level (W = 0), and C₁ is a decay constant".
- The reason: "the wave energy available to mobilize sediment on a marine shelf decays exponentially with water depth, as
  shown by Airy wave theory … We combine the depth-dependent effect of wave energy available for mobilization of sediment
  with the slope-dependent effect of gravity". "This approach is probably most appropriate for wave-dominated shelves."
- With `C₁ = 0` the profile is concave-up, "unlike most modern shelves. On modern shelves there is a nearly linear
  increase in water depth to the outer part of the shelf, and a concave-down slope is associated with an increase in
  slope declivity into greater water depths." With depth dependence, "The shelf aggrades, but the basin is left behind.
  Eventually, however, the slope becomes so steep that the topographic gradient causes increased flux into the basin
  despite the fact that D is very low".
- "Depth-dependent diffusion generates a geologically meaningful approximation of depositional transects … Slopes
  simulated by this model result from a model of a physical process rather than from an arbitrary construct based on
  empirical rules about depositional geometry."
- Numerics: implicit (Crank–Nicolson) with Newton iteration on the nonlinear D. No compaction, loading or flexure.
- Constants: standard run `C₀ = 50 000`, `C₁ = 0.05`; trials `C₀` 10 000–75 000, `C₁` 0–0.1. Units are not printed in the
  table; the flux is in m²/yr and the depth in m, so `C₀` is m²/yr and `C₁` 1/m [A]. "A value of 25,000 … is consistent
  with empirical determinations of D for deltaic systems, as tabulated by Flemings and Jordan (1989b)." **No calibration
  body**: they are trial values on a 100 km section.
- [A] Airy check: in deep water the bed's wave energy decays as `exp(−2kh)`. `C₁ = 0.05 /m` (an e-fold of 20 m) is `2k`
  for a 251 m wavelength, a deep-water period of ≈ 12.7 s (`gT²/(8π²)` = 20 m). A plausible storm period, but the paper
  does not compute `C₁` from any wave.
- Rivenæs 1992 [2: abstract]: the same equation with two grain classes (sand, mud), "arbitrary depth-dependent transport
  coefficients", compaction, a fully implicit Newton scheme. The coefficients "can be tuned".
- Landlab's `SimpleSubmarineDiffuser` (MIT license [S]; its documentation [S]): `D(h) = D₀·f₁(h)·f₂(h)`, `f₁ = 1` above
  the wave base `h_w` and `exp(−(h − h_w)/h_w)` below it; `f₂` a tidal-range fade at the shore. Defaults: wave base 60 m,
  `D₀` 100 m²/yr, tidal range 2 m. No source cited, no calibration body.

### 2.4 The physical depth function: the wave-supported gravity flow (Friedrichs & Wright 2004)

- Friedrichs & Wright 2003 [2: GSA abstract]: the equilibrium profile is "a balance between the supply of sediment by a
  river at the coast and the downslope bypassing of sediment to deep water within wave-supported turbid near-bed layers".
  It "is predicted to be deeper and broader with decreasing sediment supply, … increasing wave height and/or increasing
  wave period." Consistent with the Eel, Ganges–Brahmaputra, Waiapu, Po and Rhône [2: search snippet of the same abstract].
- The model (WSGFAM; C. Friedrichs, *Modeling clinoforms*, CSDMS slides, Oct. 2009 [S]):
  - momentum: `α·B = c_d·U_max·u_grav`, `U_max = (U_w² + v_c² + u_grav²)^½`, `c_d = 0.003`;
  - the turbulent load's ceiling: `Ri = B / U_max² = Ri_c = 1/4`, with `B` the depth-integrated buoyancy anomaly of the
    suspended sediment;
  - deposition `= −d/dx(B·u_grav) − (B·u_grav)/r` (downslope and lateral convergence);
  - "Riverine Sediment Supply = Total Mass Deposited + Bypassing"; the equilibrium bed slope follows from
    `Q_r / u_w³` with `c_d·s·g / (Ri_c²·ρ_s)` (the slide's equation is garbled in the text layer), and with linear waves
    `u_w = πH / (T·sinh kh)` it carries `(sinh kh)³`;
  - the Po's Pila mouth: `H_sig` 1 m, `T` 6 s, a flood supply of 0.2 kg/m/s for 30 days a year gives a rollover
    `h*` = 28 m and progradation 12 m/yr; `T` 12 s gives a deeper profile; tides alone (supply 1 kg/m/s) `h*` 40 m.
  - Applied to the Eel shelf (Scully, Friedrichs & Wright 2002) and the Po (Friedrichs & Scully 2007) against measured
    deposition [S, slides].
- [A] **The diffusive form.** With `u_grav ≪ U_w` and no current: `B = Ri_c·u_b²`, `u_grav = α·Ri_c·u_b / c_d`. The
  sediment's mass per area is `ρ_s·B/(s·g)` (`s = ρ_s/ρ_f − 1`), so the volume flux is
  `q = (Ri_c² / (c_d·s·g)) · u_b³ · α`. That is a diffusion in the bed slope with
  **`D_w(h) = Ri_c² · u_b(h)³ / (c_d · s · g)`**, and its steady state under a supply `q` is `α = q / D_w(h)`, the slides'
  equilibrium (without the small `{1 − (α·Ri_c/c_d)²}^{3/2}` term). The verification against the 2004 paper is owed.
- [A] Numbers (Earth: g 9.81, ρ_s 2 650, ρ_f 1 025, s 1.585), `D_w` in m²/yr **while the waves act**:

  | Wave | wave base `gT²/4π` | 10 m | 20 m | 30 m | 50 m | 80 m | 120 m |
  |---|---|---|---|---|---|---|---|
  | H 1 m, T 6 s | 28 m | 1.3 × 10⁶ | 5.3 × 10⁴ | 2.0 × 10³ | 2.5 | ~0 | ~0 |
  | H 2 m, T 8 s | 50 m | 2.0 × 10⁷ | 2.8 × 10⁶ | 4.8 × 10⁵ | 1.3 × 10⁴ | 46 | ~0 |
  | H 4 m, T 10 s | 78 m | 2.1 × 10⁸ | 4.5 × 10⁷ | 1.3 × 10⁷ | 1.4 × 10⁶ | 4.2 × 10⁴ | 340 |
  | H 6 m, T 12 s | 112 m | 8.3 × 10⁸ | 2.1 × 10⁸ | 7.9 × 10⁷ | 1.5 × 10⁷ | 1.4 × 10⁶ | 5.5 × 10⁴ |

  The diffusivity falls by 10⁴–10⁶ over a few tens of metres: a sharp rollover near the wave base, as Kaufman's
  exponential intends. The Pila case (q 0.2 kg/m/s = 7.5 × 10⁻⁵ m²/s) gives α 0.11° at 10 m and 2.6° at 20 m, a rollover
  near 20–28 m, as the slides show.
- **Two limits of the law.** It is a mud law for river-mouth shelves and subaqueous deltas (tens of metres deep). It
  says nothing of the continental slope's mass failures and turbidity currents. And its time average depends on how often
  storms meet floods (a calibration; §7 Q1).

### 2.5 Coupled to a stream-power solve: FastScape's marine component (Yuan et al. 2019)

- Yuan, Braun, Guerit et al. 2019, *EPSL* 524, 115728 [2: HAL record's abstract]: a marine method "directly coupled to a
  landscape evolution algorithm solving for the continental fluvial and hillslope erosion equations using implicit and
  O(N) algorithms", two grain sizes (silt, sand) in "a non-linear multiple grain-size diffusion equation", the flux
  exported from the continent "proportional to the bathymetric slope", compaction factors per grain. Inverted on the
  **Ogooué Delta (Gabon)** over ~5 Myr: "the best-fit values of the transport coefficients for silt in the marine domain
  are in the range of [stripped] m2/yr, in agreement with previous studies on offshore diffusion." **The range must be read
  from the paper.** The EGU 2017 abstract [S]: "a nonlinear 2D diffusion model where a source term represents mass flux
  arising from continental river erosion", solved "using an alternating direction implicit scheme"; future work "to
  better represent the deep part of that transport, i.e. in the abyssal plains or past the shelf and slope."
- `fastscapelib-fortran` `src/Marine.f90` and `examples/Margin.f90`, read [S, code; **GPL-3.0**, so the rule is rewritten
  from the paper, as the lake shore design already notes for FastScape]:
  1. the continent's eroded flux is summed down the receivers to the first node at or under the sea;
  2. "modifications made by Jean … to compute shelf depth": a topset surface falling from sea level with a **hard-coded
     slope of −10⁻⁴** (`shelfslope=-1.d-4`); the flux is carried across the shelf by multiple-flow receivers, filling to
     that surface;
  3. the rest spreads by a silt–sand coupled diffusion with constant `kdsea1`, `kdsea2` (no depth dependence), solved by
     ADI with Picard iterations to 1 m;
  4. the Margin example: `kds = 300`, sand at `kds/2` (m²/yr), sea level a parameter, no compaction.
  The topset slope is a fixed number, not a law: under the game's rules it would be a knob.

### 2.6 Compound clinoforms and moving shorelines (Swenson, Pirmez, Cattaneo)

- Swenson et al. 2000, *EJAM* 11 [2: abstract]: sedimentation in a subsiding fluvio-deltaic basin "is analogous to heat
  transfer in a generalized Stefan problem, where the basin's shoreline represents the phase front". "All subsiding
  fluvio-deltaic basins exhibit a standard autoretreat shoreline trajectory in which a brief period of shoreline advance
  is followed by an extended period of shoreline retreat."
- Swenson et al. 2005, *JGR-ES* 110, F02013 [2: abstract]: the surf zone collapsed to "a shock condition … treated as a
  moving boundary"; "The interplay of fluvial input with the wave/current field controls the basic partitioning of
  sediment between subaerial and subaqueous deltas". "Increasing the frequency or magnitude of coastal storms, decreasing
  flood frequency or discharge, and reducing grain size all increase the fraction of sediment delivered to the shallow
  marine environment."
- Pirmez, Pratson & Steckler 1998, *JGR* 103 [2: abstract]: advection–diffusion of suspended sediment at a river mouth;
  "In shallow water, shear stresses are too large to allow deposition, and sediment bypasses the topset region. With
  increasing water depth, near-bed shear stresses decrease"; the model gives "steeper foreset slopes with increased
  grain size, and an increase in foreset slope through time as clinoforms prograde into deeper water".
- Cattaneo et al. 2007, *CSR* 27 [S, Ifremer author copy]: "the depth of the clinoform rollover point … is assumed to
  reflect the seaward limit beyond which wave-current shear stress, preventing sediment deposition in the topset region,
  decreases (e.g., … Pirmez et al., 1998, Walsh et al., 2004)". On the Adriatic the rollover deepens "less than 8 m in
  the North and about 30 m in the South", and the bottomset is "energy-limited" by shelf currents, not only by supply.
  Muddy shelf clinoforms are "advection-dominated", fed alongshore "up to hundreds of km".
- Driscoll & Karner 1999 (*Mar. Geol.* 154, 383–398): 3-D clinoform modelling; abstract not reached [M: cited by Cattaneo
  for the bottomset's flux decrease].

### 2.7 What sets the shelf-break depth and the slope angle

- **The rollover follows the waves where the sea stands still.** Subaerial delta rollovers are "<5 m"; muddy and sandy
  subaqueous-delta rollovers 6–59 m and 21–57 m; "Delta-scale subaqueous clinoform trajectories … are likely to directly
  reflect changes in wave base, which in turn are modulated by variations in both relative sea level and wave climate"
  (Patruno et al. 2015 [S]).
- **Larger clinoforms stand deeper and steeper** (Patruno et al. 2015 [S]): shelf-prism rollovers 58–530 m,
  continental-margin rollovers 550–1 770 m; foreset heights 97–300 m and 590–2 700 m; inflection slopes 0.9–9.8° and
  0.9–16.2°; built over 0.2–17.6 Myr and 3.7–123.3 Myr. "Larger clinoforms are characterised by steeper foresets,
  independent of depositional environment."
- **Earth's shelf break reads its sea-level history.** "The shelf break is located at a remarkably uniform depth of
  roughly 140 m" (Gross 1972 [2: through Wikipedia]); 20–550 m, "commonly defined as 200m" (Blue Habitats, after Harris
  et al. 2014 [2]). The mean shelf depth's hypsometric peak is 40 m, "that coincides with a persistent position of sea
  level during the last 500,000 years" [2: GRID-Arendal record of a Springer chapter on global shelf geomorphology].
  Dietz & Menard 1950 argued wave base "does not account for the observed 'shelf-break'" and favoured abrasion at a
  lowered sea [2: search snippet of the AAPG abstract].
- **But a shelf edge can form above the lowstand shoreline.** Steckler et al. 1999 [2: abstract]: "The Miocene clinoform
  rollovers at the New Jersey margin had water depths of ∼60–130 m and are interpreted as the edge of a new continental
  shelf built over the older ramp. Sea-level fall was probably insufficient to drive the Miocene shorelines past the shelf
  breaks." The ramp was 1:300–1:500 before the supply rose.
- [A] **The two explanations give similar depths on Earth.** The wave base `gT²/4π` of a 12–13 s swell is 112–135 m. So
  Earth's ~140 m cannot decide between waves and lowstands. On the game's fixed sea only the waves (and subsidence) act.
- **Slope angle.** U.S. regional slopes 0.5° (Louisiana, salt) to 2.5° (NJ–Maryland) and 4.4° (west Florida, carbonate);
  local means 2.9–12.0° (Pratson & Haxby 1996 [2]). "Gently sloped margins tend to occur in regions with high sediment
  input, few modern canyons, and unstable substrates" (O'Grady et al. 2000 [2]). About 4° on average (Blue Habitats
  [2]); divergent margins ~3°, transform 4.2°, 14° at most (Mercier de Lépinay et al. 2016, read in
  `platform_margin_research.md` [S there]). Under the diffusion law the slope is `q / D` (Kenyon & Turcotte), so a high
  supply makes a steeper front unless the transport coefficient rises with it.

### 2.8 Law or calibration

| Quantity | Law | Constants and their calibration |
|---|---|---|
| Flux on the sea floor | slope-driven diffusion (Kenyon & Turcotte; Jordan & Flemings; Kaufman) | — |
| Depth dependence | Airy waves: `u_b = πH/(T·sinh kh)`; the gravity flow's `D_w ∝ u_b³` (Friedrichs & Wright) | `Ri_c = 1/4` (stratified-flow stability [M: Miles–Howard]); `c_d = 0.003` (the slides' bottom drag; named Earth calibration) |
| Waves at the coast | wind-wave growth (CEM fetch law, quoted in the lake design; fully developed limit) | the CEM's coefficients (Earth's seas); the storm wind (§7 Q1) |
| Deep, depth-independent transport | bulk transport of the delta front (Kenyon & Turcotte) | **named Earth calibration**: their Mississippi/Fraser/Rhine fits (unread), or [A] NJ 34–916 m²/yr |
| A single "marine D" (alternative) | Yuan et al. 2019 | Ogooué fit (unread); FastScape example 300/150 m²/yr (no body) |
| Kaufman's `C₀`, `C₁`, Landlab's 100 m²/yr and 60 m | — | trial or default values, **no calibration body**: not usable as game constants |
| Topset slope (FastScape) | — | hard-coded 10⁻⁴: a knob |

---

## 3. Q2: How much stays on the shelf and slope, how much reaches the deep sea

### 3.1 The supply (readings)

- "Before the proliferation of dam construction … rivers probably discharged about 20 billion tons of sediment annually
  to the ocean. Prior to widespread farming and deforestation … sediment discharge probably was less than half the present
  level" (Milliman & Syvitski 1992 [2: abstract]). [A] 20 Gt/yr is 7.5 km³/yr of solid rock at 2 650 kg/m³; under 10 Gt/yr
  is under 3.8 km³/yr.
- Humans raised the rivers' load by 2.3 ± 0.6 Gt/yr and cut what reaches the coasts by 1.4 ± 0.3 Gt/yr through reservoirs
  (Syvitski et al. 2005 [2: abstract]); the totals ~14 Gt/yr pre-human and ~12.6 Gt/yr modern [M].
- Large rivers lose 30 % to more than 90 % of their load to their flood and delta plains (Geyer, Hill & Kineke 2004 [S],
  citing Goodbred & Kuehl 1999 and Meade & Parker 1985).
- Small mountainous rivers carry far more than once counted; their sediment "is more likely to escape to the deep sea
  during high stands of sea level" through episodic events and "the narrow shelves associated with active margins"
  (Milliman & Syvitski 1992 [2]).

### 3.2 Holocene budgets at a highstand (readings)

- Ganges–Brahmaputra (Goodbred & Kuehl 1999 [2: abstract]): ~10⁹ t/yr; 1 500 × 10⁹ m³ held in the flood and delta plain
  since ~7 ka, "about one-third of the annual discharge"; the rest between "the prograding subaqueous delta
  (1970 × 10⁹ m³) and transport to the deep-sea Bengal fan via a nearshore canyon". [A] If the whole is 3 × 1 500, the
  subaqueous delta holds ~44 % and the fan ~23 %.
- Eel shelf: at most ~20 % of the river's mud trapped on the shelf (Sommerfield & Nittrouer 1999), revised to ~50 %
  (Warrick 2014) [2: USGS records through a search]. Poverty shelf (New Zealand): ~25 % of the input stays (Miller &
  Kuehl) [2: search]. Ayeyarwady: 70–80 % accumulates near the delta [2: search].
- Much of a subaqueous delta's rock moves alongshore, not across: modern subaqueous deltas "form laterally extensive
  (up to 10²–10³ km), shore-parallel traps for river-fed sediments on the shelf, at the expense of sediment bypass across
  the shelf to the basin floor (e.g., in the Yangtze River delta …)" (Patruno et al. 2015 [S]).

### 3.3 Over Myr (readings)

- Shelf transit is fast: 24 modern rivers would build a shelf-edge delta in 8.5–116.5 kyr, "depending on fluvial
  sediment supply, delta width, shelf volume and shelf transport rates" (Burgess & Hovius 1998 [2: abstract]); "the
  formation of shelf-edge deltas in <0.15 Myr during relative sea-level stillstands" (Patruno et al. 2015 [S]).
  [A] A macro pass is 10⁵–10⁷ yr, so **the shelf is at its equilibrium within every pass**; only the slope's
  progradation is slow.
- Carvajal, Steel & Petter 2009 [S]:
  - margins under 1 000 m water: clinoforms <1 000 m high, shelf-edge progradation <60 km/My, aggradation <270 m/My;
    deeper margins: clinoforms >1 000 m, progradation <40 km/My, aggradation <2 500 m/My;
  - "sediment volume proportion in the slope and basin floor is >70% of the marine budget (at times close to 80%)" on the
    Lewis margin; "in the Gulf of Mexico this fraction averages about two thirds of total volume (Galloway et al., 2009)";
  - New Jersey (Steckler et al. 1999): supply 1.5 m²/yr → progradation ~1 km/My, aggradation ~12 m/My; 5 m²/yr → 5 km/My
    and 15 m/My; 10–40 m²/yr → ~17 km/My and 43 m/My;
  - "sediment supply (and not sea level) is likely to be the key limiting factor on the growth of shelf margins".
- Deep-sea fans grew at every sea-level state, some "predominantly … during periods of sea-level highstand"; delivery
  depends on "narrow shelves" and climatic pulses (Covault & Graham 2010 [2: abstract]).
- Basin-floor fan area correlates with the long-term deposition rate and the slope length; catchment area with shelf
  area (Sømme et al. 2009 [2: abstract], 29 systems).

### 3.4 What limits what stays: the shelf's room

- The shelf keeps the room between its floor and the waves' equilibrium profile (the topset): "In subaqueous deltas …
  deposited during a relative sea-level stillstand, the main parameter limiting accommodation on the shelf is the
  intensity of the oceanographic regime" (Cattaneo et al. 2007 [S]). The closure depth of the shoreface (Hallermeier
  1981, `h_c = 2.28·H_e − 68.5·H_e²/(g·T_e²)`, quoted in the lake design) bounds the beach's active profile; the gravity
  flows carry mud deeper, to the rollover (§2.4).
- Once the topset is full, the shelf keeps only what new room is made: its subsidence (B223 laws 1–2), the deposit's own
  isostatic sinking and the sea's rise. Everything else crosses the shelf edge and builds the slope (Carvajal et al.
  [S]; Kaufman et al. [S]: "The shelf aggrades, but the basin is left behind").
- Under steady supply on a subsiding margin the shoreline first advances, then retreats ("autoretreat", Swenson et al.
  2000 [2]). A bench reading, not a rule to add.
- **In the diffusion law this partition is not a parameter**: it is the solution. Earth's 2/3–80 % is a reading.

### 3.5 The deep sea's long-term fate, and what the game lacks

- Earth's ocean floor holds ~3.37 × 10⁸ km³ of sediment today (GlobSed, read in `cover_and_basement_sources.md` §2.5).
  [A] Over 3.61 × 10⁸ km² of ocean [M] that is ~0.93 km. It is a standing stock: the oldest ocean floor is Jurassic [M].
- Earth removes trench sediment by subduction: ~1.65 km³/yr of trench sediment, beside ~1.3 km³/yr of eroded forearc
  (Clift & Vannucchi 2009 [2: a search snippet of their review; a Durham page gives the same 1.65 "Armstrong Units"]).
  [A] Set against the pre-farming supply (under 3.8 km³/yr of solid rock), that is more than 40 % of it, though the
  trench figure's porosity basis was not read.
- **The game has no sink.** [A] The generator-25 bench's 6.1–6.5 × 10⁸ km³ to the sea, spread over the home planet's
  3.84 × 10⁸ km² of ocean (radius 6 342 km, 75.9 % sea), is 1.6–1.7 km of rock. With Airy sinking at
  `(ρ_s − ρ_w)/(ρ_m − ρ_w)` = 0.60 (ρ_s 2 400), the floor rises ~0.63–0.67 km on average, and the running sea (a fixed
  water volume) rises by about that. The land's own rebound and lowering act at the same time; the net is a bench reading.
  It may re-open the W7/W8 drowning on old low plains. §7 Q4.

---

## 4. Q3: What can run on 8 km nodes in the implicit solve

### 4.1 Scale

[A] On 8.192 km nodes: passive-margin shelves (88.2 km mean) are 10.8 nodes, active (31 km) 3.8, all margins (57 km) 7.0;
slopes 35.6–46 km are 4.3–5.6 nodes (widths: Harris et al. 2014 through Blue Habitats [2]). A 2.5° slope drops 358 m a
node, 4° 573 m. The rollover's tens of metres are far under a node but well over the height step (a sixteenth of a
metre). The macro solve can hold a shelf, its break and its slope; the shoreface (a few hundred metres to ~1 km) belongs
to the fine levels, as for lakes.

[A] Diffusion lengths `√(D·Δt)`: D 10² m²/yr over 10⁶ yr is 10 km (one node); D 10⁴ over 10⁷ yr is 316 km (39 nodes).
The step must be implicit.

### 4.2 Inputs per node

| Input | Read by | Does the solve compute it? |
|---|---|---|
| Water depth `h = sea_z − z` on sea nodes | `D(h)` | **yes**, every pass (the running sea) |
| Floor slope | the flux | **yes** (`z`, `chord_m`) |
| Rock at each river mouth | the source | **computed but discarded**: `walk_step` holds the volume at each tree's end on an `ocean` node, and `pass_on` the rest over a full body's spill; both only add to `to_sea`. A per-node array is bookkeeping, no new law |
| Storm wave `H`, `T` at the coast | `u_b(h)` | **no**. `coast_band` is a scaled Earth storm height (no period, no wind). The wind speed per 2° cell exists inside the seasons chain (`SeasonWinds`), not in `Climate`; no fetch walk at 8 km; the climate holds mean winds, not storms |
| Gravity, fluid and rock densities | `s`, `g`, the load | **yes** (body facts; `land.rs` 3 300 / 2 800 / 1 030; the sediment's own density is not a constant there) |
| Distance to the coast | only an equilibrium-profile form (Bruun/Dean, a fill-to-profile walk) | **no** (the lake design plans a shoreline flood at 128 m) |
| Grain at the mouth (sand/mud split) | a two-class form (Rivenæs; Yuan) | **no** at 8 km; the river's discharge and slope at the mouth are there, so the Shields competence of `l1::delta_fans` could be read at 8 km [A] |
| The shelf's new room | what the shelf keeps | **partly**: the rebound loads deposits; thermal sag and margin subsidence are B223 laws 1–2 |
| Step | the implicit step | **yes**, each sweep's share of the pass |

### 4.3 Numerics

- The equation is a nonlinear diffusion on the sea nodes with a zero-flux coast and a source at each mouth. Kaufman et al.
  solved it implicitly with Newton iterations, FastScape with ADI and Picard iterations to 1 m [S]. A backward-Euler step
  whose node-to-node fluxes are antisymmetric keeps the rock exactly [A]; the remainder under a sixteenth is carried as the
  deposit carries it today.
- ADI needs grid lines; the cube-sphere lattice breaks them at the face seams. A conjugate-gradient or multigrid solve
  over the 8-neighbour stencil fits the lattice. The same bytes on any number of cores (B64) needs every reduction summed
  in a fixed order (the `par::per_range` pattern).
- [A] Size: the home planet has ~8.8 M nodes (scaled from 4.65 M at 4 612 km), ~6.7 M of them sea. At 414 passes × 8
  sweeps that is 3 312 nonlinear solves. To measure, not to argue: solve once a pass instead of once a sweep (the shelf is
  in equilibrium within a pass, §3.3), restrict to the nodes the rock reaches, or use multigrid.
- **A cheaper candidate, also lawful.** Because the shelf equilibrates within a pass, a walk like the game's own
  `deposit_basins` could do it in O(N): from each mouth, down the sea floor's descent, fill each node's room up to the
  equilibrium surface (the topset at `α = q/D_w(h)`, §2.4; the front at `S = q/K`, §2.1) and pass the rest on, ending in a
  level fill of the deep basin. It needs the per-mouth supply per unit width and a distance or path from the coast. It
  is the FastScape idea (§2.5) with its fixed topset slope replaced by the law. Bench both; keep the one the pictures and
  the readings prefer.

### 4.4 Isostasy and the sea under the new load

- Laid rock already enters `pending` (every deposit subtracts) and sinks at 0.848 over the flexural block.
- [A] Under water the load is the rock less the water it replaces. Airy: `d = s·(ρ_s − ρ_w)/(ρ_m − ρ_w)` = 0.56 / 0.60 /
  0.65 of the thickness for ρ_s 2 300 / 2 400 / 2 500 (ρ_m 3 300, ρ_w 1 030). The game's 0.848 over-sinks a marine
  deposit by ~30–50 %, and a filled sea floor ends lower than Airy puts it (the same factor as
  `cover_and_basement_sources.md` §2.1).
- The running sea rises by the displaced volume on its own; that is the law, not a defect. Its size is §3.5.

---

## 5. Q4: Readings to check a bench against (never targets)

| Reading | Value | Source |
|---|---|---|
| Shelf area | 32.24 × 10⁶ km², 8.91 % of the ocean | Harris et al. 2014 through Blue Habitats [2] |
| Shelf width, mean | passive 88.2 km (max 778), active 31 km (max 412), all 57 km | Harris et al. 2014 through Blue Habitats and Wikipedia's table [2] |
| Shelf break depth | ~140 m; 20–550 m; "commonly defined as 200m" | Gross 1972 [2]; Blue Habitats [2] |
| Rollovers built at a still sea | subaqueous deltas 6–59 m (mud), 21–57 m (sand); NJ Miocene shelf edges 60–130 m | Patruno et al. 2015 [S]; Steckler et al. 1999 [2] |
| Larger clinoforms | shelf-prism rollovers 58–530 m, foresets 97–300 m high; margin 550–1 770 m, 590–2 700 m | Patruno et al. 2015 [S] |
| Slope width | passive 46 km, active 35.6 km, all 41.5 km; foot at ~3 000–4 000 m | Harris et al. 2014 through Blue Habitats [2] |
| Slope angle | regional 0.5–4.4° (U.S.), ~3° divergent, 4.2° transform, ~4° all | Pratson & Haxby 1996 [2]; Mercier de Lépinay 2016 [S there]; Blue Habitats [2] |
| Topset/shelf gradient | mud-prone subaqueous-delta shelves 0.01–0.38° and 23–376 km wide; sand-prone ≥0.26°, 5–32 km | Patruno et al. 2015 [S] |
| Share past the shelf edge, >1 Myr | ~2/3 (Gulf of Mexico) to >70–80 % (Lewis) | Carvajal et al. 2009 [S] |
| Shelf-margin rates | progradation <40–60 km/My, aggradation <270 m/My (to <2 500 in very deep margins) | Carvajal et al. 2009 [S] |
| Passive-margin sediment | ~12.8 km at the New Jersey COST B-2 site; tectonic subsidence up to 4 km | `cover_and_basement_sources.md` §2.2 [S there] |
| Ocean sediment stock | ~3.37 × 10⁸ km³ (~0.93 km mean) | GlobSed, `cover_and_basement_sources.md` §2.5 [S there] |
| Global supply | ~20 Gt/yr pre-dam, under half before farming | Milliman & Syvitski 1992 [2] |

Earth's shelves carry its glacial lowstands and its subduction; the game has neither. A gap to these readings is
something to explain, not a constant to turn (B38).

---

## 6. A body with little or no water

- **No water** (`has_water` false): no ocean nodes, no `to_sea` (every tree ends in a closed body, which the deposit
  already fills). The law has no domain and no source: it lays nothing. No switch.
- **A small sea**: the same law on its few sea nodes; short shelves where little rock arrives.
- **A sea and no air**: `u_b = 0`, so `D_w = 0`; only the bulk transport of the front acts, a Gilbert-type delta front
  (Kenyon & Turcotte; Swenson et al. 2005's "terrestrial-dominated" end, through Cattaneo et al. 2007 [S]).
- **Another fluid** (a hydrocarbon sea): `s = ρ_s/ρ_f − 1` and `g` change; the waves follow the air's density and the
  wind (the CEM law scales by `g` and the wind speed). No Earth number enters except the named calibrations.

---

## Recommended law for the bench (law 4)

**The rock that reaches the sea spreads over the sea floor by slope-driven diffusion whose coefficient falls with depth
as the waves' reach falls** (Kenyon & Turcotte 1985; Jordan & Flemings 1991; Kaufman et al. 1991; the depth function by
Friedrichs & Wright 2004):

`∂z/∂t = ∇·(D(h)·∇z) + q_mouth / A` on the sea nodes, zero flux at the coast, `h = sea_z − z`,

`D(h) = D_g + f_w · Ri_c² · u_b(h)³ / (c_d · s · g)`, `u_b(h) = π·H / (T · sinh(k·h))`, `ω² = g·k·tanh(k·h)`.

- `q_mouth`: the rock the deposit walk now books to the sea, kept per mouth node (bookkeeping).
- `H`, `T`: the coast's storm wave from the climate's wind by the CEM growth law (the one the lake design names); which
  wind is §7 Q1.
- `Ri_c = 1/4`, `c_d = 0.003`, `s`, `g`: physical, the drag named.
- `f_w`: the share of time the flows run (named Earth calibration, open, §7 Q1).
- `D_g`: the delta front's bulk transport, a **named Earth calibration**: Kenyon & Turcotte's fits (to read), or the NJ
  arithmetic 34–916 m²/yr marked weak; Yuan et al.'s Ogooué fit as a cross-check (to read).
- Solved implicitly once a sweep (or once a pass if the cost says so), the rock kept exactly (B54/B56); the load into
  `pending`.

**On the bench, in two steps, each with maps and side views on the home planet and a dry body:**
1. `D_g` alone: the deltas' fronts and the slopes (Gilbert-type everywhere).
2. Add the wave term: the shelves, their breaks, the rollover depths.

Readings each step: the shelf's width and break depth by margin, the slope angle, the share of the to-sea rock past the
shelf edge, the sea's rise over the history (§3.5), and B39/B47's convergence gate. If the implicit solve is too slow,
bench the O(N) fill-to-equilibrium walk (§4.3) beside it.

---

## Open questions for the owner

1. **The waves for the shelf law.** The macro climate holds mean winds; the shelf is shaped by storms. Options:
   - (a) the storm wave from the mean wind and a named Earth wind distribution (the ratio of the storm to the mean
     wind; a Weibull shape [M]);
   - (b) today's `coast_band` storm height (Earth's 10 m scaled), with a period from the fully developed sea [M];
   - (c) wait for the weather step's storm list (live state, not in the solve).
   And `f_w`, the share of time the flows run: a named Earth calibration (Eel/Po), or 1 with the supply read as the
   flood-time supply (the slides' Pila case).
2. **`D_g`'s calibration body**: Kenyon & Turcotte's Mississippi/Fraser/Rhine fits (paper to read), Yuan et al.'s Ogooué
   (paper to read), or the New Jersey arithmetic (weak)?
3. **The rebound under water**: load a marine deposit by `(ρ_s − ρ_w)/(ρ_m − ρ_w)` (0.56–0.65) instead of 0.848, with law
   4 or with the cover marker? It also needs a sediment density (2 300–2 500 kg/m³, named).
4. **The deep sea's sink.** Earth subducts ~1.65 km³/yr of trench rock; the game keeps it all, and the running sea rises
   ~0.6 km [A] if the generator-25 total is laid. Measure first, then: accept the rise; or research a sediment-subduction
   law at the convergent margins (the incoming cover × the convergence rate), a fifth law.
5. **Glacio-eustasy.** Earth's ~140 m breaks carry its lowstands; the game's sea never falls (its glacial epoch cuts ice
   but keeps the water). Shelf breaks by waves alone (60–130 m at New Jersey formed so)? Accept?
6. **One rock class or two.** One bulk class (Kaufman, Kenyon & Turcotte) now; sand and mud with their own coefficients
   (Rivenæs; Yuan) only with a grain split at the mouth (the Shields competence, as the lakes' deltas).
7. **Compaction.** The game lays rock at the volume it was cut (no porosity), as its hollows do. Keep that, or Athy's
   porosity law (FastScape's exponential, named)?
8. **SL6.** Nothing new crosses: the result is the rows' height under the sea. The cover's base (the cover doc's Q2) would
   carry the marine cover's thickness if the owner rules it.

---

## Sources

**Read at source [S]**
- Carvajal, C., Steel, R. & Petter, A. (2009). Sediment supply: the main driver of shelf-margin growth. *Earth-Sci. Rev.*
  96, 221–248. doi:10.1016/j.earscirev.2009.06.008 (a reading-list copy, full text).
- Cattaneo, A., Trincardi, F., Asioli, A. & Correggiari, A. (2007). The Western Adriatic shelf clinoform: energy-limited
  bottomset. *Cont. Shelf Res.* 27, 506–525. doi:10.1016/j.csr.2006.11.013 (Ifremer author copy).
- Flemings, P.B. & Grotzinger, J.P. (1996). STRATA: freeware for analyzing classic stratigraphic problems. *GSA Today*
  6(12), 1–7 (the author's copy; the parameter table is an image).
- Flemings, P.B. & Jordan, T.E. (1990). Stratigraphic modeling of foreland basins: interpreting thrust deformation and
  lithosphere rheology. *Geology* 18, 430–434. doi:10.1130/0091-7613(1990)018<0430:SMOFBI>2.3.CO;2 (course copy).
- Friedrichs, C.T. (2009). *Modeling clinoforms* (slides, CSDMS, October 2009; WSGFAM after Friedrichs, Wright, Scully &
  Ma 2001–2009); the equilibrium-profile equation partly garbled in the text layer.
- Geyer, W.R., Hill, P.S. & Kineke, G.C. (2004). The transport, transformation and dispersal of sediment by buoyant
  coastal flows. *Cont. Shelf Res.* 24, 927–949 (WHOI copy).
- Kaufman, P., Grotzinger, J.P. & McCormick, D.S. (1991). Depth-dependent diffusion algorithm for simulation of
  sedimentation in shallow marine depositional systems. *Kansas Geol. Surv. Bull.* 233, 489–508 (KGS HTML).
- Landlab `SimpleSubmarineDiffuser` documentation and license (MIT).
- Patruno, S., Hampson, G.J. & Jackson, C.A-L. (2015). Quantitative characterisation of deltaic and subaqueous
  clinoforms. *Earth-Sci. Rev.* 142, 79–119. doi:10.1016/j.earscirev.2015.01.004 (open access).
- Yuan, X., Braun, J. & Guerit, L. (2017). Linking continental erosion to marine transport and sedimentation. EGU2017-13534.
- `fastscapelib-fortran`: `src/Marine.f90`, `examples/Margin.f90` (GPL-3.0), and its routine reference
  (`FastScape_Set_Marine_Parameters`).
- The game: `crates/terrain/src/solve.rs` (`walk_step`, `pass_on`, `sweep_grouped`, `rebound`, `coast_band`, the pass loop),
  `climate.rs`, `strata.rs`, `land.rs`; `docs/investigation/2026-10-04/phase2_census.txt` item 5.

**Secondary or abstract [2]**
- Blue Habitats (GRID-Arendal) shelf and slope pages, tables after Harris, P.T., Macmillan-Lawler, M., Rupp, J. & Baker,
  E.K. (2014). Geomorphology of the oceans. *Mar. Geol.* 352, 4–24. doi:10.1016/j.margeo.2014.01.011.
- GRID-Arendal record of a Springer chapter on global shelf geomorphology (doi:10.1007/978-3-319-25121-9_7): the 40 m peak.
- Burgess, P.M. & Hovius, N. (1998). *J. Geol. Soc.* 155, 217–222. doi:10.1144/gsjgs.155.2.0217.
- Carlson, Flemings & Grotzinger (1994), AAPG Annual Convention abstract (dual-component STRATA).
- Clift, P.D. & Vannucchi, P. (2004) *Rev. Geophys.* 42, RG2001, and Clift et al. (2009) review: the 1.65 km³/yr (search
  snippets; a Durham page).
- Covault, J.A. & Graham, S.A. (2010). *Geology* 38, 939–942. doi:10.1130/G31081.1.
- Dietz, R.S. & Menard, H.W. (1950), *AAPG Bull.* 35 (search snippet).
- Friedrichs, C.T. & Wright, L.D. (2003), GSA abstract; (2004) *Coastal Eng.* 51, 795–811 (paper unread).
- Goodbred, S.L. & Kuehl, S.A. (1999). *Geology* 27, 559–562.
- Gross, M.G. (1972). *Oceanography: A View of the Earth* (through Wikipedia).
- Jordan, T.E. & Flemings, P.B. (1991). *JGR* 96(B4), 6681–6699. doi:10.1029/90JB01399.
- Kenyon, P.M. & Turcotte, D.L. (1985). *GSA Bull.* 96, 1457–1465 (GSW abstract; equations through a University of
  Victoria EOS course lecture).
- Milliman, J.D. & Syvitski, J.P.M. (1992). *J. Geol.* 100, 525–544. doi:10.1086/629606.
- O'Grady, D.B., Syvitski, J.P.M., Pratson, L.F. & Sarg, J.F. (2000). *Geology* 28, 207–210.
- Pirmez, C., Pratson, L.F. & Steckler, M.S. (1998). *JGR* 103(B10), 24141–24157. doi:10.1029/98JB01516.
- Pratson, L.F. & Haxby, W.F. (1996). *Geology* 24, 3–6.
- Rivenæs, J.C. (1992). *Basin Research* 4, 133–146. doi:10.1111/j.1365-2117.1992.tb00136.x.
- Sommerfield & Nittrouer (1999); Warrick (2014); Miller & Kuehl; the Ayeyarwady budget (search snippets).
- Sømme, T.O. et al. (2009). *Basin Research* 21, 361–387. doi:10.1111/j.1365-2117.2009.00397.x.
- Steckler, M.S. et al. (1999). *Mar. Geol.* 154, 399–420. doi:10.1016/S0025-3227(98)00126-1.
- Swenson, J.B., Voller, V.R., Paola, C., Parker, G. & Marr, J.G. (2000). *Eur. J. Appl. Math.* 11, 433–452.
- Swenson, J.B., Paola, C., Pratson, L., Voller, V.R. & Murray, A.B. (2005). *JGR-ES* 110, F02013.
  doi:10.1029/2004JF000265.
- Syvitski, J.P.M. et al. (2005). *Science* 308, 376–380. doi:10.1126/science.1109454.
- Wright, L.D. & Friedrichs, C.T. (2006). *Cont. Shelf Res.* 26, 2092–2107 (abstract snippet).
- Yuan, X., Braun, J., Guerit, L. et al. (2019). *EPSL* 524, 115728. doi:10.1016/j.epsl.2019.115728 (HAL abstract, its
  numbers stripped).
- Read in this repository's other studies: Mercier de Lépinay et al. 2016 (`platform_margin_research.md`); Straume et al.
  2019 GlobSed and the COST B-2 well (`cover_and_basement_sources.md`); Hallermeier 1981 and the CEM fetch law
  (`2026-10-19/lake_shore_laws_design.md`).

**From memory [M], to verify before use**
- Driscoll, G.M. & Karner, G.D. (1999). *Mar. Geol.* 154, 383–398 (abstract not reached).
- Miles (1961) and Howard (1961): the stratified-flow criterion `Ri_c = 1/4`.
- Pierson & Moskowitz (1964): the fully developed sea; a Weibull wind distribution.
- Syvitski et al. 2005's totals (~14 Gt/yr pre-human, ~12.6 Gt/yr modern).
- Hallermeier's outer limit of the shoal zone (`d_i`).
