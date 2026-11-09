# HyLands' rock-strength landslides, read for a deterministic steady port (ruling B209)

Read-only literature and source study, 2026-11-07. The owner's ruling B209: *"Port HyLands' method"* — the bedrock landslide
process of HyLands (Culmann's criterion with the rock's cohesion and friction), into the game's 16 m steady solve, the same
bytes on every host.

The question behind it: the bench tried Culmann as a POINT-WISE CAP inside `refine::steady` (`hillslope_relief`,
`BedLaw::rock_hold`, `CliffLaw::rise_over`, the pillar bound; B207–B208, bench only). It never converged: every tile ran to
the 180-pass bound and left single-point crest teeth 20–50 m tall. This note reads what HyLands actually does, what it makes,
and how its process can be turned into a steady form that converges.

It builds on `2026-11-06/cliff_law_sources.md` (Culmann, Schmidt & Montgomery), `2026-11-07/rock_mass_strength_sources.md`
(the rock families W/F/B) and the status file's B207–B208 entries. It does not repeat them.

**Marks.**
- **[S]** read at source (full text, or the source file and line).
- **[Sa]** the abstract read at source (OpenAlex record).
- **[2]** secondary (a later author's description).
- **[A]** my own arithmetic or inference. The scripts are in the session scratchpad, not the repo.
- **[R]** read in this repository.

---

## 0. The answer in brief

1. **HyLands' landslide is stochastic, local and resolution-bound** [S].
   - A cell steeper than φ can fail. Its chance is `P_s = H_s/H_c`, where `H_c` is Culmann's critical height and `H_s` is ONE
     cell's drop to its steepest-descent receiver in both shipped codes. The paper's text says "to its highest neighbour".
   - A trigger fires with probability `1 − exp(−dt/t_LS)` per step. `t_LS` is the trigger events' mean recurrence time.
   - The slide starts at the receiver (the toe). Every connected upslope cell above a cone through the toe is cut down to the
     cone. The cone's slope is the mean of `tan φ` and the steepest slope at the toe.
   - The debris runs out by Carretier's nonlocal rule.
2. **What it makes** [S, Campforts et al. 2022].
   - At dynamic equilibrium the hillslopes' MODAL slope sits at `tan φ`.
   - `t_LS` and `C` only set how far the right tail of oversteepened patches reaches past `tan φ`.
   - It also makes quasi-planar hillslopes with closely spaced straight channels, a lower drainage density, sediment stored in
     valleys and channels that keep moving.
   - No cliffs are reported. Strength contrasts were not studied; they are listed as future work.
   - HyLands' φ is a landscape's modal slope (38°, or `tan φ` = 1.2), not a rock mass's friction. Its `C` is 15 kPa, an
     "effective" cohesion fitted on landslide inventories.
3. **Two calibrations collide** [A].
   - HyLands' pair (15 kPa, 38°) never lets a tall slope go under 38°, and stands vertical only to 4.6 m.
   - The game's families are UPPER-ENVELOPE fits (c 60–270 kPa, φ 20–23°). They stand vertical to 17–62 m, and their tall
     slopes fall to 20–23°.
   - Both are "Culmann on Earth's landscapes". They describe different things (§5.2).
4. **The faithful expected-value form needs two numbers no law gives** [A]: `t_LS` and the grid spacing.
   - HyLands' long-run slope lies between `φ` and the Culmann envelope. Where it lies depends on how often triggers come
     against how fast the slope steepens.
   - The one-cell trigger reads the cell size. A 16 m link of the sedimentary family fails surely only past 74°; a 128 m link
     past 49°.
5. **The deterministic limit is lawful and scale-free** [A]. It is HyLands' certain-failure boundary `P_s ≥ 1`, read on CHORDS
   (any lower point `q` to any point `p`) instead of one cell.
   - `H ≥ H_c(atan(H/d))` is exactly `H ≥ R(d)`, where `R` is the game's `CliffLaw::rise_over`.
   - The stable set is `z(p) ≤ min_q [z(q) + R(d(p,q))]`: a min-plus erosion of the surface by a concave kernel.
   - It only lowers. It is idempotent: applied once, it is its own fixed point.
   - It reads only OTHER, lower points' heights, never the point's own relief. That removes the anti-monotone feedback that
     made B207–B208 oscillate.
   - Its crests are a continuous field of the distance to the channels, so single-point teeth cannot form at its fixed point.
6. **It is computed exactly with no all-pairs search** [A].
   - `R` is concave, so it is the lower envelope of M tangent lines `a_k + b_k·d`.
   - Each line's field `D_k(p) = min_q [z(q) + b_k·d(p,q)]` is one Dijkstra over the Delaunay graph.
   - So the bound is `min_k [a_{f(p)}(b_k) + D_k(p)]`. 12–16 lines hold `R` within 1 %.
   - The M layers are independent, so they run on all cores with the same bytes.
7. **Recommended (§6).**
   - Replace the per-link tan-35° cap in the 16 m steady solve with this chord envelope, after each pass's fluvial step.
   - Read each point's family from the drawn coarser ground, never from its moving height.
   - Stand slopes at the TIME-MEAN of HyLands' failure cycle, `β = (3β_c + φ)/4`: from the post-failure plane `(β_c + φ)/2` up
     to critical. The critical form `β_c` is benched beside it as the upper bound.
   - Discard the slid volume, as the steady form discards every eroded volume.
   - On the families this time-mean form gives:
     - faces shorter than the vertical height `H_v` (17/35/62 m) at 72–73°;
     - 51° at 160 m (crystalline);
     - 34–41° at 320 m;
     - Earth's threshold-landscape mode of 30–40° for typical relief.
   - Then the 128 m level, with the same machinery: the tall walls and the limit to relief live there (B96's form).

---

## 1. Sources read

| Source | What | Access | Licence |
|---|---|---|---|
| Campforts, B., Shobe, C. M., Steer, P., Vanmaercke, M., Lague, D. & Braun, J. (2020). HyLands 1.0: a hybrid landscape evolution model to simulate the impact of landslides and landslide-derived sediment on landscape evolution. *Geosci. Model Dev.* 13, 3863–3886. doi:10.5194/gmd-13-3863-2020 | the method, Eqs. 1–12, Table 1, the Namche Barwa run | full PDF [S] | CC BY 4.0 |
| Campforts, B., Shobe, C. M., Overeem, I. & Tucker, G. E. (2022). The art of landslides: how stochastic mass wasting shapes topography and influences landscape dynamics. *JGR Earth Surface* 127, e2022JF006745. doi:10.1029/2022JF006745 | the Poisson trigger, the landforms, the slope distributions | full PDF, author-hosted (charlieshobe.com) [S] | CC BY |
| Landlab `src/landlab/components/bedrock_landslider/bedrock_landslider.py` and `cfuncs.pyx`, master at commit `f33ceec` (2026-02-24) | the maintained implementation (B. Campforts) | source [S] | MIT ("Copyright (c) 2013 The Landlab Team") |
| TopoToolbox `ttlem/hylands/LS_cullman.m`, commit `1418449` (2020-03-16) | the GMD paper's own code | source [S] | GPL (`gpl.txt` at the repo root); **read for the algorithm only, never copied** |
| Ellis, M. A., Densmore, A. L. & Anderson, R. S. *Evolution of mountainous topography in the Basin and Range Province* (manuscript, ceri.memphis.edu/people/ellis/Zscape/Zscape2.pdf) | Zscape's landslide rule in words, steady-state facets | full text [S]; publication status unknown | — |
| Hergarten, S. *SOC in Landslides* (chapter draft, issibern.ch/teams/s-o-turbulence/hergarten_landslides.pdf) | Densmore 1998's algorithm in detail and a critique; Hergarten 2012's rule | full text [S]; for Densmore and Hergarten 2012 it is [2] | — |
| Densmore, Ellis & Anderson (1998). *JGR* 103(B7), 15203–15219. doi:10.1029/98JB00510 | — | abstract [Sa]; full text refused (Cloudflare, HTTP 403) | — |
| Densmore, Anderson, McAdoo & Ellis (1997). Hillslope evolution by bedrock landslides. *Science* 275, 369–372. doi:10.1126/science.275.5298.369 | the bean-pile experiment | abstract [Sa] | — |
| Hergarten, S. (2012). Topography-based modeling of large rockfalls and application to hazard assessment. *GRL* 39, L13402. doi:10.1029/2012GL052090 | — | abstract [Sa]; rule via the chapter [2] | — |
| Jeandet, L., Steer, P., Lague, D. & Davy, P. (2019). Coulomb mechanics and relief constraints explain landslide size distribution. *GRL* 46. doi:10.1029/2019GL082351 | HyLands' cohesion range | abstract [Sa] | — |
| Tucker, G. E. & Hancock, G. R. (2010). Modelling landscape evolution. *ESPL* 35, 28–50. doi:10.1002/esp.1952 | review | abstract [Sa]; closed | — |

**For the port:** port from the papers' equations and from Landlab (MIT). The TopoToolbox MATLAB is GPL: read for the
algorithm only, never copied.

---

## 2. The algorithm, as published and as coded

### 2.1 Culmann's critical height

    H_c = (4C / ρg) · sin β · cos φ / (1 − cos(β − φ))          GMD 2020 Eq. 8; JGR 2022 Eq. 14 [S]

- C is cohesion, ρ the rock density (2 700 kg/m³ in both papers), g gravity (9.81 m/s²), β the local slope and φ the friction
  angle.
- Both papers cite it from Densmore et al. (1998) and Champel (2002).
- It is the same form as the game's `CliffLaw` (`refine.rs`, built in tangents with roots only) [R].
- Landlab computes it with β = atan(steepest downhill slope), and zero where `1 − cos(β − φ) ≤ 0` (lines 440–448) [S].

### 2.2 The trigger

**Unstable cells** [S, GMD Eq. 7 text; JGR §4.1.4.4]. Only cells whose slope β exceeds φ can slide. Landlab sets
`spatial_prob = 0` where `atan(slope) ≤ φ` (line 455).

**The spatial probability.** `P_s = H_s / H_c` (GMD Eq. 7, JGR Eq. 13) [S].
- **The paper's text:** "H_s is the local hillslope height calculated as difference between every cell in the landscape and
  its highest neighbor" (GMD p. 3868; JGR p. 8, the same words).
- **Both codes:** the drop to the cell's steepest-descent RECEIVER.
  - MATLAB: `H = el(FD_single.ix) − el(FD_single.ixc)` (LS_cullman.m l. 60).
  - Landlab: `height_cell = topo − topo[flow__receiver_node]`, with flooded nodes set to 0, **capped at
    `MAX_HEIGHT_SLOPE = 100` m** (lines 14, 435–438).
- `P_s` is clipped at 1 (Landlab l. 456).

**The temporal probability.**
- **GMD 2020, Eq. 9:** a random `r ∈ [0,1)` compared against `p_LS`. The extracted text is garbled; the text around it ("t_LS
  ≥ dt"; "If t_LS equals dt, the number of landslides per time step is solely controlled by H_s/H_c") reads as `r·t_LS/dt <
  p_LS ⇒ slide` [A].
  - The MATLAB draws `rand < p`, then keeps a random `round(n·dt/t_LS)` of the critical nodes without replacement (l. 71–73)
    [S].
- **JGR 2022:** a Poisson model (Crovelli 2000), `P_t = 1 − e^(−dt/t_LS)` (Eq. 12), and `p_fail = P_t·P_s` (Eqs. 9, 15) [S].
  - Landlab: `temporal_prob = 1 − exp(−dt/t_LS)`, `combined = temporal·spatial`, `sliding = rand < combined` (lines 459–463);
    the generator is NumPy's global one, seeded once (`seed=2021`, l. 340–342) [S].
- **The critical node.** It is the RECEIVER of each sliding cell, made unique (MATLAB l. 72; Landlab l. 467–469) [S]. So the
  slide starts at the toe below the oversteepened link.

### 2.3 The failure surface and the slide's extent

**The failure plane.** "The failure plane with a dip θ_c bisects the local topographic slope β and the material's angle of
internal friction φ": `θ_c = (β + φ)/2` (GMD Eq. 6, JGR Eq. 16) [S].

**The codes average TANGENTS, not angles** [S]. They use `(tan φ + s_slide)/2`, where `s_slide` is the steepest slope from
the critical node to an upslope neighbour steeper than `tan φ`.
- MATLAB l. 105–114; Landlab l. 507–529.
- The Landlab docstring's worked case: friction 1 m/m, gradient 10 m/m, so the plane is "(1 + 10)/2 = 5.5 m/m" (lines 80–88).

The two forms agree at moderate slopes and part near vertical. With φ = 38° [A]:

| β (°) | 45 | 55 | 65 | 75 | 85 |
|---|---:|---:|---:|---:|---:|
| paper, angle mean (°) | 41.5 | 46.5 | 51.5 | 56.5 | 61.5 |
| code, tangent mean (°) | 41.7 | 47.8 | 55.6 | 66.1 | 80.7 |

**The surface is a CONE, not a plane** [S]. The new height of each candidate cell is `crit_el + distance·slope`, with the
Euclidean distance from the critical node (MATLAB l. 117–118; Landlab l. 537–547).

**The region grows by a queue** [S] (GMD §2.2.1; MATLAB l. 116–140; Landlab l. 533–609).
- It starts from the critical node's upslope 8-neighbours.
- A cell above the cone is lowered to it, and its higher 8-neighbours are queued.
- It stops when the queue empties or the slide reaches its size limit.
  - GMD: `A_LSmax`.
  - Landlab: `max_pixelsize_landslide`, default 1e9, and a hard 10⁵ cells.
- A cell taken by one slide cannot start another this step. JGR: "Landslides cannot overlap" [S].
- The soil is taken first, then the bedrock.

### 2.4 Runout and deposition

The deposition flux is `D_s = (Q_s/w)/L`, with the transport distance `L = dx / (1 − (S/S_c)²)` [S].
- GMD Eqs. 11–12; JGR Eqs. 17–18.
- `S_c` is set equal to `tan φ`.
- `L` is infinite (no deposition) where `S ≥ S_c`, and `dx` where `S < 0`.

The routing [S]:
- The debris goes to the downslope cells in proportion to slope (multiple flow directions).
- It is processed upstream to downstream (`cfuncs.pyx` l. 39–65).
- Each cell's deposit is limited so the deposit's surface keeps the minimum angle δ (l. 53–60).
- Lakes found by filling sinks take debris and do not erode.

A fraction `Ff_hill` of the slid volume leaves as fines (Landlab l. 614–617) [S].

### 2.5 Parameters and calibrations [S]

| Run | dx | dt | C | φ | t_LS | U | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| Namche Barwa (real DEM, 500 yr, no uplift) | 20 m | 5 yr | 15 kPa | 38° | 2×10⁴ yr | 0 | GMD Table 1, §3.2.3 |
| Synthetic, intense landsliding period | 20 m | 5 yr | 15 kPa | 35° | 2×10³ yr | 1 mm/yr | GMD Table 1 |
| Eight uplift scenarios to equilibrium, 225 Myr | 50 m | 500 yr | 15 kPa | tan φ = 1.2 (50.2°) | 10⁴ yr | 0.1–1 mm/yr | JGR Table 1 |
| Landlab defaults | — | — | 10 kPa | tan φ = 1.0 | 10⁵ yr | — | `__init__` l. 232–249 |
| MATLAB defaults | — | — | 10 kPa | `Sc_fixed` 1 | 500 yr | — | `HYLANDS_set.m` |

How the values were chosen:
- **φ is "comparable to the mode of the topographical slope distribution"**: 37–39° for Namche Barwa (Larsen & Montgomery
  2012), set to 38° (GMD §3.2.3).
- **C**: "a value in the range of previously optimized cohesion for the Himalaya"; Jeandet et al. (2019) found 10–35 kPa.
  These are "lower than geomechanical values representing large-scale rock strength", ascribed to post-earthquake weakening
  (GMD p. 3868, §3.2.3).
- **t_LS** "should be a function of the frequency (or return time) of triggering events"; "Evaluation of model sensitivity to
  changing values for t_LS is a natural avenue for further work" (GMD §3.2.3). **No calibration.**

**Spatial variability** [S]. The MATLAB accepts a per-cell `C_eff` and a per-cell `Sc_Map` for φ (l. 59, 64–66). Landlab
takes scalars as documented.

### 2.6 Time-step and resolution dependence [S, A]

- **Time step.** It enters only through `P_t = 1 − e^(−dt/t_LS)` [S]. The landslide geometry is instantaneous.
- **Resolution: the trigger.** `H_s` is one cell's drop, so for a given slope `P_s ∝ link length` [A]. The angle where one link
  fails with certainty (`P_s = 1`) falls as the cell grows [A]:

| Pair (c, φ) | 8 m | 16 m | 20 m | 50 m | 128 m |
|---|---:|---:|---:|---:|---:|
| W (60 kPa, 20°) | 73° | 65° | 62° | 51° | 41° |
| F (150 kPa, 21°) | 80° | 74° | 71° | 60° | 49° |
| B (270 kPa, 23°) | 84° | 79° | 77° | 68° | 56° |
| HyLands 2020 (15 kPa, 38°) | 64° | 58° | 56° | 50° | 46° |

- **Resolution: the runout.** `L = dx/(1 − (S/S_c)²)` reads `dx` [S].
- **The authors on resolution** [S]: "there is a resolution effect: due to DEM noise or heterogeneity, the algorithm might
  select small landslides of one or two cells on very steep hillslope patches" (GMD §3.2.4).

### 2.7 The algorithm as pseudocode, from the Landlab source

```
per step dt:
  for every node i:                                   # bedrock_landslider.py 435–463
      Hs[i] = min(z[i] - z[recv[i]], 100 m); Hs[flooded] = 0
      β = atan(S_steepest[i])
      Hc = 4C/(ρg) · sin β · cos φ / (1 − cos(β − φ))   (0 where the gap ≤ 0)
      Ps = (β > φ) ? min(Hs/Hc, 1) : 0
      slide[i] = rand() < (1 − exp(−dt/t_LS)) · Ps
  critical = unique(recv[i] for slide[i])             # the TOE, not the steep cell
  for c in critical (in order; removed from the list once swallowed by another slide):
      up = 8-neighbours n of c with z[n] > z[c] and (z[n] − z[c])/|n − c| > tan φ
      if none: continue
      t_plane = (tan φ + max over up of (z[n] − z[c])/|n − c|) / 2
      queue = up
      while queue and size ≤ max:
          n = pop_front(queue)
          z_new = z[c] + |n − c|·t_plane                # a CONE about the toe
          if z_new < z[n]:
              remove soil first, then rock, down to z_new; vol += (z[n] − z_new)·dx²
              queue += 8-neighbours of n higher than z[c] (deduplicated, order kept)
      point_source[c] += vol/dt · (1 − Ff)
  runout: upstream→downstream, deposit (Qs/dx)/L/(1−porosity) per node, capped so the
          deposit keeps angle δ to its receivers; the rest split to receivers by slope
```

---

## 3. The lineage

**Densmore, Ellis & Anderson (1998), via Hergarten's chapter [2].**
- Landslides start only at the LOWEST pair of neighbouring sites on a hillslope where the slope between them exceeds φ.
- `H_c` comes from Mohr–Coulomb. Failure has the probability `p = H/H_c + r·t`, where t is the time since the last event there
  and r a weakening rate.
- The failure plane dips at `θ = (β + φ)/2`. The volume above it is the slide's MAXIMUM. The actual volume is "directly
  proportional to the time since the last landslide initiated at this location, limited by the maximum volume" (from Densmore
  et al. 1997's bean experiments).

**Zscape's own words [S].** "The instantaneous probability of landsliding at any point is equal to the ratio of the actual
hillslope height to the maximum stable hillslope height (as defined by the Culmann criterion ...), which is in turn a function
of the landscape-averaged rock strength."
- Debris moves down the steepest descent with forward and side look angles of 1° and 3°, three nodes wide.
- Triangular facets form "predominantly by landsliding" and keep "a well-defined rock mass angle of repose"; the steady state
  takes about 10⁵ years.

**Hergarten's critique [S, of Densmore].** "The derivation of the most likely dip angle θ and the maximum stable height
difference H_c are wrong. The authors considered the height difference H and the slope angle β between the considered sites
as independent", and the landslide part is "just a combination of ad hoc rules".

**Hergarten (2012), via the chapter [2].** A site's chance of instability is `(s − s_min)/(s_max − s_min)`, with s_min = 1 and
s_max = 5. A failed site is cut "until its slope decreases to s_min", and its eight neighbours are tested in the same event.
It is applied to Alps, Himalaya and Rockies DEMs for rockfall statistics only, with no landscape evolution.

**Jeandet et al. (2019) [Sa].** Mohr–Coulomb with rupture planes intersecting the topography reproduces landslide-area
distributions, with effective cohesion 10–35 kPa and friction 20–45°.

**Densmore et al. (1997) [Sa].** "Frequent small slides produce irregular hillslopes, on which steep toes and head scarps
persist until being cleared by infrequent large slides."

---

## 4. What landforms HyLands produces

From Campforts et al. 2022 (the scenarios at dynamic equilibrium after 225 Myr) [S], unless marked.

**Low uplift (0.1–0.3 mm/yr), no landslides.** The slopes stay below φ: the maximum gradient is about 0.3 m/m, the histogram
skews left (−0.81), and the slope–area plot rolls over as in soil-mantled terrain (§5.1).

**Landslides begin above 0.4 mm/yr** (scenario 4).
- Small scars and colluvial cones at modest relief.
- Large scars at high relief.
- The debris travels far on steep slopes, because `L → ∞` as `S → S_c`.

**The modal slope sits at φ.** "The landslide-prone model runs produce landscapes with a modal slope close or equal to the
tangent of the angle of internal friction (1.2 m m⁻¹), the extent of the right tail of the slope distribution is controlled by
the probability for critical slopes to fail" (§5.3).

**The tail is set by t_LS and C alike.**
- "The fraction of slope gradients that exceed the angle of internal friction at dynamic equilibrium is controlled by" t_LS.
- "Cohesion (C) has a similar effect".
- "Figures 6b and 6c are almost identical given the similar effect of t_LS and C."
- So in the published results, rock strength acts on the oversteepened TAIL, not on the hillslopes' mode.

**Forms.**
- "Elongated, quasi-planar hillslopes bearing closely spaced, quasi-parallel, channel-like features", formed because "sufficient
  time elapses between landslide events for channels to develop on former landslide failure planes".
- A flat region in slope–area space, and a drainage density falling nonlinearly past 0.4 mm/yr.
- Sediment stored in and around the valleys, not on the hillslopes.
- Landslide dams and epigenetic gorges. Channel mobility hovers about 0.16 % per kyr.
- At high uplift `k_sn` levels off at a maximum "imposed by the angle of internal friction which will eventually turn all
  landscape parts into landslides".

**The slope distribution.** The skew is −0.40 and −0.15 at the highest uplifts: "more symmetrical", as observed. Taiwan's DEM
reaches 2 m/m, or 63°.

**Return times.** Near ridges 10³–10⁴ yr; near valleys up to 5×10⁵ yr. They are not the same as t_LS (§5.2).

**Cliffs.** None reported. The method is "based on finite slope mechanics and assumes a planar rupture geometry" (GMD §4.2).

**Strength contrasts.** None studied. "More advanced landslide algorithms that can account for bedrock strength variability
(Campforts, Vanacker, et al., 2020; Neely et al., 2019)" are listed among the processes omitted (JGR §6).

**The slope–relief relation.** HyLands publishes none. Its height dependence is only `H_c(β)` inside the trigger. The relief
form is Schmidt & Montgomery's (`cliff_law_sources.md`) [R].

---

## 5. What this means for the game [A unless marked]

### 5.1 HyLands' mode is the game's tan 35° already

- HyLands' φ is a landscape's modal slope: 38° measured at Namche Barwa, or 50° in the 2022 runs. The game's `TAN_REPOSE`
  0.70 (35°, Burbank et al. 1996) is the same kind of number [R].
- In HyLands, cohesion lengthens the tail of steeper patches. A faithful steady port of HyLands with HyLands' own calibration
  is therefore today's 35° hold plus a cohesion tail whose size depends on `t_LS`, which nothing calibrates.

### 5.2 Two Culmann calibrations of Earth's landscapes, not the same thing

| Pair | H_v (vertical to) | R(16 m) | R(64 m) | R(256 m) | R(1 024 m) | Large-H angle |
|---|---:|---:|---:|---:|---:|---:|
| W (60 kPa, 20°, 20 kN/m³) | 17 m | 35 m / 65° | 71 m / 48° | 182 m / 35° | 544 m / 28° | → 20° |
| F (150 kPa, 21°, 25 kN/m³) | 35 m | 55 m / 74° | 98 m / 57° | 229 m / 42° | 641 m / 32° | → 21° |
| B (270 kPa, 23°, 26.25 kN/m³) | 62 m | 84 m / 79° | 135 m / 65° | 290 m / 49° | 771 m / 37° | → 23° |
| HyLands 2020 (15 kPa, 38°, ρ 2 700) | 4.6 m | 25 m / 58° | 74 m / 49° | 245 m / 44° | 888 m / 41° | → 38° |
| HyLands 2022 (15 kPa, tan φ 1.2) | 6.3 m | 36 m / 66° | 106 m / 59° | 363 m / 55° | 1 338 m / 53° | → 50° |

`R(d)` is the tallest planar slope over a horizontal run d, with its mean angle; it is the game's `rise_over`. The families'
pairs are from `rock_mass_strength_sources.md` §7.

- Schmidt & Montgomery fitted the UPPER ENVELOPE of hillslope height against gradient [R]. Their pair is the boundary Earth's
  slopes stay under.
- HyLands' pair sets a stochastic trigger, so the slopes it makes cluster at φ under that envelope.
- Read as a deterministic bound, HyLands' pair has no limit to relief below 38°. The families' pairs draw tall slopes under 35°
  and let short ones stand far steeper.
- B209 asks for rock strength by rock, which only the families carry. **The choice of pair is the owner's** (§7, risk 1).

### 5.3 Why the bench's point-wise cap oscillated

The bench capped each point (`steady`, the `rock_by_kind` arm) [R]:
- by `rock_hold(h, province, relief)`, a link's cap read at its hillslope's relief `top(foot) − h(foot)`;
- by `h(foot) + rock_rise(run)` toward ONE foot down its own drainage;
- by the pillar `max(neighbours) + P_f`.

Three things in that cap feed back against convergence:
1. **The cap falls as the crest rises** (anti-monotone). Raising a crest raises the relief, which lowers the cap; the next pass
   lowers the crest, the relief falls and the cap rises again. B208 measured this as every tile at 180 passes. Keeping the
   tallest relief damped it but did not settle it.
2. **The family is read at the point's own moving height** (`rock_hold(h[c], …)` → `bed_of(h)`). A point that rises across a
   bed contact changes its own bound. A two-state flip at contacts is possible.
3. **Each point's cap is a 1-D constraint along its own drainage path.**
   - Two crest neighbours draining to opposite sides are not bound to each other.
   - B208's "relief read once" run, with no feedback, still left 827 teeth.
   - The per-link cap allows a crest point anything up to its own link's critical height over its receiver.

### 5.4 The deterministic limit: the chord envelope

**Certain failure on a chord.** For any lower point q and any point p at horizontal distance d, the slope between them fails
for certain (`P_s ≥ 1`, the boundary of HyLands' trigger, and Culmann's own criterion) when `H ≥ H_c(atan(H/d))`.
- For fixed d, the left side minus the right side increases with H.
- So the condition is exactly `H ≥ R(d)`, the root of `H = H_c(atan(H/d))`. This is the same R as `CliffLaw::rise_over`.
- A check: the one-link certainty angles of §2.6 are `atan(R(L)/L)`. For example F at 16 m: atan(55/16) = 73.8°.

**The stable set.** `z(p) ≤ min_q [z(q) + R_f(d(p,q))]` for every pair: Schmidt & Montgomery's limit to relief, in 3-D.

**Its properties.**
- **Lowering only and monotone.** Raising any q raises every bound. A point's own height never enters its bound. The family is
  fixed per point (§6).
- **Idempotent for one family.** R is concave with `R(0) = H_v > 0`, so `R(a + b) ≤ R(a) + R(b) − R(0)`. The kernel with 0 at
  d = 0 is therefore min-plus idempotent, and one application of the operator is its own fixed point.
  - With per-point families a weak point between two strong ones can pass on a tighter bound. Two applications, or the outer
    passes, settle it.
- **No teeth.** Write `E(p)` for the envelope's value at p. Where the fluvial value is huge (crests), the point stands at `E(p)`.
  - E is a minimum over the same channel sources. Neighbours differ by at most `R(d + ℓ) − R(d) ≈ R'(d)·ℓ`.
  - At 16 m that is 9–20 m per link for d ≥ 64 m (R' 0.58–1.24).
  - E's local maxima are the points equidistant from several channels: pyramid peaks and knife-edge arêtes. They are not
    single points standing tens of metres over all their neighbours.
- **The R(0) jump.**
  - Next to its own source the envelope steps by `H_v` (17/35/62 m). Every channel can be flanked by a wall up to `H_v` tall,
    where the river law demands steep ground (§7, risk 4).
  - The envelope also still allows a point to stand up to R(16 m) (35/55/84 m) over a neighbour. A free-standing one-cell
    pillar of that height is lawful by 2-D Culmann, which analyses a semi-infinite slope, not a column.
  - B208's pillar bound, the unconfined strength over unit weight (8.6/17.5/31 m), is the 3-D guard. Keep it as a measured
    option, run as a lowering-only step after the envelope.

### 5.5 Which state to stand at: four deterministic forms

| Form | Angle a slope of height H stands at | What it is |
|---|---|---|
| A. critical | `β_c(H)` | HyLands' `P_s = 1` boundary; Earth's upper envelope; the steepest stable form |
| B. post-failure | `(β_c + φ)/2` | HyLands' failure surface (the paper's angle form) just after a slide |
| C. time-mean | `(3β_c + φ)/4` | the mean of a slope steepening steadily from B to A, then failing |
| D. seeded phase | `β_B + u·(β_A − β_B)`, with `u` a named per-patch scatter in [0, 1) | the same cycle at a phase u: the slide's unrecoverable age (T9) |

`β_c = 90°` under `H_v`. Every form is computed in tangents with roots only, by the half-angle identity `tan((a+b)/2) = (sin a +
sin b)/(cos a + cos b)` on `sin = t/√(1+t²)`, `cos = 1/√(1+t²)`. Vertical gives `tan(45° + φ/2)`.

The angle each form gives, crit / time-mean / post-failure, in degrees:

| H | W | F | B |
|---:|---|---|---|
| 20 m | 84 / 68 / 52 | 90 / 73 / 56 | 90 / 73 / 56 |
| 40 m | 61 / 51 / 41 | 85 / 69 / 53 | 90 / 73 / 56 |
| 80 m | 46 / 40 / 33 | 62 / 52 / 42 | 81 / 66 / 52 |
| 160 m | 37 / 33 / 28 | 47 / 41 / 34 | 60 / 51 / 42 |
| 320 m | 31 / 28 / 25 | 38 / 34 / 29 | 47 / 41 / 35 |
| 640 m | 27 / 25 / 24 | 32 / 29 / 27 | 39 / 35 / 31 |

The height each form allows over a run d, crit / time-mean / post-failure, in metres:

| d | W | F | B |
|---:|---|---|---|
| 16 m | 35 / 27 / 20 | 55 / 41 / 23 | 84 / 53 / 24 |
| 64 m | 71 / 61 / 50 | 98 / 81 / 64 | 135 / 107 / 81 |
| 256 m | 182 / 162 / 142 | 229 / 200 / 170 | 290 / 249 / 206 |
| 1 024 m | 544 / 505 / 464 | 641 / 585 / 527 | 771 / 695 / 615 |

**Reading the forms.**
- The time-mean form puts typical hillslopes (200–500 m) at 28–41°, inside Earth's threshold-landscape mode of 30–40°
  (`rock_mass_strength_sources.md` §4). Short faces stand at 50–73°.
- The critical form reproduces Earth's upper envelope, so it should over-steepen the typical slope. B192's bench, a per-point
  hold at the critical slope for the hillslope's height (Chuckanut's pair), gave 45.3 % of links over 35° at the walker's
  folded belt, against San Gabriel's 17.6 % [R].
- Form C assumes failure exactly at critical and steady steepening in between. HyLands' stochastic ramp fails earlier, so its
  mean lies lower, at a place set by `t_LS`, which is uncalibrated.
- Form D restores HyLands' broad, symmetric slope distribution, which Campforts 2022 holds against the narrow peak a
  deterministic threshold gives. It is the owner's look to judge.

### 5.6 Cost on about 400 000–560 000 points

A 16 m domain holds about 560 000 points on the home planet [R].

**The direct form** is a minimum over every lower point within a hillslope's run (up to km). That is 10⁴–10⁵ pairs a point:
refused.

**The tangent form.**
- R is concave, so `R(d) = min_k (a_k + b_k·d)`, where `a_f(b) = max_d [R_f(d) − b·d]` is read off the `rise` table (256
  entries). It is infinite for `b ≤ tan φ_f`.
- Each slope's field `D_b(p) = min_q [z(q) + b·d_graph(p,q)]` is one Dijkstra from every point at once (each point a source at
  its own height). The arc weight is `b·len`.
- With slopes shared by the three families (a geometric set from `tan φ_W` ≈ 0.36 to `R'(0⁺)` ≈ 1.5), the families differ only
  in their intercepts `a_f(b)`.
- **Accuracy.** Measured on R [A]: 8 lines within 2.1 % (≤ 12 m at 2.7 km), 12 within 0.8 %, 16 within 0.4 %. Every miss is an
  over-estimate, so it lets a slope stand slightly taller.
- **Work.** M ≈ 12–16 Dijkstras of N points and about 6N arcs (the Delaunay mean degree): about 10⁸ relaxations a sweep.
  - Estimated 0.6–2.4 s on one core and 0.1–0.3 s on 14 cores: the layers are independent and the minimum over them is
    order-free, so the bytes are the same on any core count (B64).
  - Run every pass, that may double or triple a tile's time; every 4th pass plus the last is cheaper. Both must be MEASURED.
- **Keys** quantised to 1/4 096 m with ties by index, as `tree::flood` does. That gives one order on every host.
- **Graph distance.** Delaunay paths run a few per cent longer than straight lines (an estimate, not measured here), so the
  cones are slightly faceted. They are
  faceted at random, with no lattice direction (G-GRID), and the error is in the tall direction.
  - Labels carrying the source's Euclidean distance would follow HyLands' own Euclidean cone, but are no longer exact.

---

## 6. Recommended port: the chord envelope in the 16 m steady solve

**Where it goes.** A new arm of `refine::steady`, bench only first. The `None` path stays byte for byte.

**What it reads.**
- Each point's family (W/F/B, `rock_family` of `BedLaw::rock` at the bed of its DRAWN coarser ground `s.base[p]`), fixed for
  the whole solve.
- The family's `CliffLaw` on the body's gravity.
- The form (C by default, A for the bench's upper bound).
- The graph `s.graph` and the link lengths `s.geom.len`.
- Nothing new crosses: no SL6 ask.

```
// ONCE PER BODY AND FAMILY (deterministic, roots only):
//   from CliffLaw's (ln H, t_c(H)) table, the form's tangent t_F(H):
//     A: t_c ;  B: tan((β_c+φ)/2) ;  C: tan((β_c + β_B)/2)      (half-angle identity on sin/cos from t)
//   rise_F = [(H / t_F(H), H)]  rising in run                    (as CliffLaw::rise)
//   slopes b[0..M]: geometric, tan φ_W .. max_f R'_f(0+)         (shared by every family)
//   a[f][k] = max over the table of (H − b[k]·run)  (∞ where b[k] ≤ tan φ_f)

struct Envelope { b: [Gf; M], a: [[Gf; M]; 3] }

fn envelope(z: &[Gf], s: &Setup, env: &Envelope, fam: &[u8]) -> Vec<Gf> {
    // the M layers are independent: scoped threads, one layer each
    let layers = (0..M).map(|k| {
        let mut d = z.to_vec();                                     // every point a source at its own height
        let mut heap = BinaryHeap::from((0..n).map(|p| Reverse((key(d[p]), p))));
        while let Some(Reverse((kp, p))) = heap.pop() {
            if kp != key(d[p]) { continue; }                        // stale entry
            for (m, len) in s.graph.neighbours(p) {
                let c = d[p] + env.b[k] * len;
                if c < d[m] { d[m] = c; heap.push(Reverse((key(c), m))); }
            }
        }
        d
    });
    // bound(p) = min_k a[fam p][k] + D_k(p)  — at p itself this is z(p) + R(0) > z(p): never binds
    (0..n).map(|p| layers.iter().enumerate()
                 .map(|(k, d)| env.a[fam[p]][k] + d[p]).fold(z[p], Gf::lesser)).collect()
}

fn steady_b209(s, ncell, settle, bound, law, provinces, env) -> Vec<Gf> {
    let fam: Vec<u8> = (0..n).map(|p| family_of(law, s.base[p], provinces[p])).collect();   // FIXED
    let mut h = s.base.clone();
    for pass in 1..=bound {
        let t = tree(&h, &s.outlet, &s.graph, &s.geom.len);
        let q = accumulate(&t, &s.water);
        for &c in &t.order {                                        // receivers first, as today
            if s.outlet[c] || t.recv[c] == NONE { h[c] = s.base[c]; continue; }
            let r = t.recv[c];
            let k = law.erodibility_at(h[c], provinces[c]);         // B202, as today
            // the river's steady rise over the link, bounded only by the ONE-LINK chord (the envelope's own
            // term for q = r): no 35° cap, no relief read
            let rise = (river_slope(s.rate[c] / k, q[c]) * t.link[c]).lesser(R_form(fam[c], t.link[c]));
            let full = h[r] + rise;
            h[c] = if pass == 1 { full } else { (h[c] + full) * HALF };
        }
        let e = envelope(&h, s, env, &fam);                         // lowering only, once (or twice) a pass
        for p in 0..n { h[p] = h[p].lesser(e[p]); }
        // optional, measured: the pillar, h[p] ≤ max_neighbours(h) + P_f, lowering only, then the envelope again
        if settled(cell_means(h), last, settle) { break; }
    }
    h
}
```

**Why it should converge.**
- Each pass is today's damped fluvial step followed by a projection onto a set that is fixed for fixed sources.
- The projection is monotone and non-expansive: it moves no point by more than the largest move of its sources.
- None of B207–B208's anti-monotone reads remain: no relief, no own-height family, no single chosen foot.
- The tree still switches between passes, as today. That is the one thing not proved here. B92/B93's measured settle covers it
  now; it must be measured again.

**What happens to the slid rock: it is discarded.**
- The steady form keeps no sediment layer, and every eroded volume already leaves with the river.
- HyLands' own equilibrium stores its debris in the valleys (§4).
- Talus at the toes (Glade's calibration, R-1) is its own later step.

**The order of work.**
1. Bench forms A and C (and D if the owner wants it) on B207's stands and the eight mountain stands of the 2026-11-07 status
   entry (`surface_bench … --mountains`).
2. Read for each, beside today and San Gabriel's 16 m readings (17.6 / 2.80 / 0.069 %):
   - links over 35°, 45°, 55° and 63°;
   - points over all neighbours by 10 and 20 m;
   - the passes to settle (must be under the bound on every tile);
   - the envelope's share of points that bind;
   - each binding source's distance against the buffer (the seam reach);
   - the time a tile.
   - Side views.
3. If one form is chosen, the 128 m level gets the same envelope through the one tile machinery (B81). At 16 m, B96's form
   draws only the law's detail under 128 m, so the limit to relief and walls taller than one 128 m run can only appear there
   (B192's finding).
4. HR5 tests before any commit:
   - the envelope against the direct all-pairs minimum on a small graph;
   - its idempotence;
   - R read back from the tangents within the stated error;
   - the `None` path's bytes.

---

## 7. Risks and what is uncalibrated

**Risks.**
1. **The calibration (§5.2).**
   - The families are Earth upper envelopes. HyLands' pair is an effective trigger value at the landscape mode.
   - Standing at the families' critical envelope draws Earth's steepest slopes as the typical ones.
   - The time-mean form is my construction [A], resting on a sawtooth assumption with no published test.
2. **Too many crags** (rock-mass note §7.6 risk 1). With the 35° per-link cap gone, every hillslope where the river law wants
   steep ground stands at the envelope. Measure against San Gabriel and Neely's 45–48° mean on bare rock.
3. **A narrow slope distribution.** A deterministic threshold gives the narrow peak Campforts 2022 calls "at odds with the
   broader, symmetrical to right-skewed distributions that are commonly observed". Form D is the lawful cure (a named scatter of
   an unrecoverable age).
   - Its patch key must not follow the node or tile grid. Key it on the irregular 128 m points (`cell_of`), or on the binding
     toe's point identity.
   - The patch edges become scarps up to the forms' difference (tens of metres): head scarps, judged by eye.
4. **Walls at every channel.**
   - The `R(0) = H_v` step lets steep first-order gullies get walls of 17–62 m (crit) or 73° faces (time-mean).
   - Inner gorges are real in fast-incising terrain, but not along every gully.
   - B97's pinned channels stood as walls (7.09 % over 63°) [R].
5. **Seams.**
   - The envelope reaches a hillslope's run, up to km. The 16 m domain's buffer is a quarter node, 2 km [R].
   - Raster points within about 1 km of the domain's edge can miss a binding source outside it.
   - At 16 m B96's form removes the 128 m means, which softens this, but G-SEAM must read it.
6. **Convergence.**
   - Not proved under tree switching (§6).
   - The family is fixed from the drawn coarser ground. A point whose final height lies in another bed keeps the drawn ground's
     family: a small, deterministic misread.
   - The per-bed erodibility (B202) still reads the moving height, as today.
7. **Cost.** 2–6× a tile, estimated (§5.6). Must be measured.
8. **Low gravity.**
   - Every height scales as `1/g`. On a Moon-like body B rock stands vertical to 376 m.
   - On waterless bodies the fluvial standing is the transient law (B179). The envelope only bounds what something else
     raises, so it adds nothing there, but nothing limits short walls either.
9. **The pillar.** 2-D Culmann allows a one-cell pillar up to R(16 m). Whether teeth remain at the fixed point is a
   measurement. B208's pillar bound is the 3-D guard to keep ready.

**Uncalibrated.**
- **HyLands' own constants:**
  - `t_LS` (no calibration, by the authors' own statement);
  - the 100 m cap on `H_s` in Landlab (a cap; refused by B23);
  - the runout's `dx` reference length;
  - `Ff_hill`.
  None is used by the recommended port.
- **The port's choices:**
  - the family table (rock-mass note §7.5);
  - the families' φ for basalt, limestone and the other borrowed rocks;
  - the time-mean's linear-steepening assumption;
  - the phase scatter's distribution (uniform by that assumption).
- **The comparison readings:** San Gabriel and Oregon at 16 m (B97) are readings, never targets (B38).

**Discrepancies to remember when reading HyLands.**
- The paper's `H_s` is "to the highest neighbour"; the codes use the receiver.
- The paper's failure plane is an angle mean; the codes take a tangent mean.
- GMD 2020's temporal rule is a subsampling of critical nodes; JGR 2022's is a Poisson probability.

---

## 8. Not reached or not read

- Densmore et al. 1998's full text: the Durham repository and Wiley refused automated access (Cloudflare, HTTP 403). The
  algorithm is read through Hergarten's chapter and the Zscape manuscript.
- Champel et al. 2002 (*JGR* 107(B6), doi:10.1029/2001JB000578), Egholm, Knudsen & Sandiford 2013 (*Nature* 498, 475–478,
  doi:10.1038/nature12218) and Tucker & Hancock 2010: closed.
- Hergarten & Neugebauer 1998 (*GRL* 25, 801) and Hergarten 2012's full text.
- Larsen & Montgomery 2012 (*Nat. Geosci.* 5, 468), the source of HyLands' 37–39° modal slope.
- Campforts, Vanacker et al. 2020, the strength-variability work JGR 2022 points to.
- The HyLands movies (TIB AV portal, doi:10.5446/45969 etc.) and Campforts 2022's figshare movies.
- The `BCampforts/hylands_modeling` notebooks.

---

## 9. Sources

- Campforts, B., Shobe, C. M., Steer, P., Vanmaercke, M., Lague, D. & Braun, J. (2020). *Geosci. Model Dev.* 13, 3863–3886.
  doi:10.5194/gmd-13-3863-2020. https://gmd.copernicus.org/articles/13/3863/2020/ [S]
- Campforts, B., Shobe, C. M., Overeem, I. & Tucker, G. E. (2022). *JGR Earth Surface* 127, e2022JF006745.
  doi:10.1029/2022JF006745. Author copy: https://www.charlieshobe.com/wp-content/uploads/2023/06/campforts2022art.pdf [S]
- Landlab, `src/landlab/components/bedrock_landslider/bedrock_landslider.py` and `cfuncs.pyx`, commit `f33ceec68e87`.
  https://github.com/landlab/landlab. MIT [S]
- TopoToolbox, `ttlem/hylands/LS_cullman.m`, `ttlem/HYLANDS_set.m`, commit `141844923cb2`.
  https://github.com/wschwanghart/topotoolbox. GPL; read only [S]
- Ellis, M. A., Densmore, A. L. & Anderson, R. S. *Evolution of mountainous topography in the Basin and Range Province*
  (manuscript). http://www.ceri.memphis.edu/people/ellis/Zscape/Zscape2.pdf [S]
- Hergarten, S. *SOC in Landslides* (chapter draft). https://www.issibern.ch/teams/s-o-turbulence/hergarten_landslides.pdf
  [S; for Densmore 1998 and Hergarten 2012, [2]]
- Densmore, A. L., Ellis, M. A. & Anderson, R. S. (1998). *JGR* 103(B7), 15203–15219. doi:10.1029/98JB00510 [Sa]
- Densmore, A. L., Anderson, R. S., McAdoo, B. G. & Ellis, M. A. (1997). *Science* 275, 369–372.
  doi:10.1126/science.275.5298.369 [Sa]
- Hergarten, S. (2012). *GRL* 39, L13402. doi:10.1029/2012GL052090 [Sa]
- Jeandet, L., Steer, P., Lague, D. & Davy, P. (2019). *GRL* 46. doi:10.1029/2019GL082351 [Sa]
- Tucker, G. E. & Hancock, G. R. (2010). *ESPL* 35, 28–50. doi:10.1002/esp.1952 [Sa]
- In the repository [R]:
  - `crates/terrain/src/fine/refine.rs` (`steady`, `hillslope_relief`, `CliffLaw`, `BedLaw`);
  - `crates/terrain/src/fine/tree.rs`;
  - `crates/terrain/src/fine/l2.rs`;
  - `docs/investigation/2026-11-07/rock_mass_strength_sources.md`;
  - `docs/investigation/2026-11-06/cliff_law_sources.md`;
  - the status file's B207–B208 entries.
