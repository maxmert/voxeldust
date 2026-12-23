# The 128 m canopy as the fold of the 16 m law: sources for a sub-cell distribution of area and soil

Research for the rung 7–9 canopy front (B227: every coarser level shows the fold of the finer law). This note is read-only:
the code was read, no build was run and no store was opened. Marks: **[S]** read at source (full text or the section
quoted); **[A]** abstract only; **[2] SECOND-HAND** (a later paper or index quoting it); **[M]** from memory, still to
check; **[C]** the game's code; **[D]** derived here.

**The problem in two lines.** The 128 m law reads every point of a 128 m cell at the outlet's whole upslope area (×64 in
16 m cells) and at the soil of a surface whose curvature is nearly zero, so it draws 0.753 crowns on the plain against the
16 m fold's 0.445. The β 0.43 quantiles (`drainage_quantiles`) give 0.586 / 0.545 with almost no spatial structure: a
single number per cell has to carry a distribution that the 16 m ground forms below 128 m.

## 0. In brief

- **No single published law gives the whole sub-cell distribution from coarse data.** Hydrology's practice either fits
  the moments of the distribution per catchment (TOPMODEL; Pradhan 2006) or computes on the fine DEM and averages
  (Pelletier 2016's global 1 km product). The law-grade pieces that exist, combined below, all come from the laws the
  game's own 16 m solve already runs:
  1. **The channel head is the crossing of the creep slope and the river slope.** This is the 16 m solve's own rule
     (`refine.rs`: the gentler of `soil_slope` and `river_slope` sets each point) [C]. It is Perron et al. 2009's
     transition, where `L_c² ≈` the drainage area at which convex hillslopes turn into concave valleys [S]. For a general
     incision law the scale is Theodoratos et al. 2018's `l_c = (K⁻¹·Dⁿ·U^(1−n))^(1/(n+2m))` [S]. It adds no new constant.
  2. **Below the channel head, unchannelled flow keeps its specific area (area per unit contour) at every resolution.**
     Quinn et al. 1991/1995 weight by contour length [A]; Ducharne 2009 shows that the classical index's shift with DEM
     resolution is mostly the `ln C` of the pixel length [S]. So a sheet-flow 128 m cell's 16 m rows take
     `A₁₆ = 8·(A₁₂₈ − 1) + k`, k = 1..8 (the side ratio, 8), **not** `64·A₁₂₈` (the area ratio) [D].
  3. **Above the channel head the network's area law applies.** That is `P(A ≥ a) ∝ a^(−β)` with β ≈ 0.43–0.45 under
     D8 (Rodríguez-Iturbe et al. 1992 [2]). It is the middle region of Perera & Willgoose 1998's three-region cumulative
     area distribution (CAD); the hillslope region below it follows another law [A].
  4. **The soil on a steady creep hillslope has a uniform depth `h = h₀·ln(P₀/e)` and needs no curvature.** This follows
     from Heimsath's production law at steady state, `P₀·e^(−h/h₀) = e` [D]. The 16 m creep hold is built so that the
     divergence is exactly `(ρr/ρs)·e` [C], and Roering/Hurst's `C_HT = −(ρr/ρs)·E/D` is the same statement [S]. On the
     calibration body it gives 0.22–0.50 m for Oregon's 70–150 m/Myr, against the 0.4 m measured on hilltops [S, via
     Grieve 2016]. Valley and hollow cells take the gathered depth.
- **Recommended:** one joint quantile set of `(weight, A₁₆, capacity)` per 128 m cell from items 1–4, the "two-regime set"
  (§2.1). It reads only what the 128 m level holds: its upslope area, the rate the 16 m solve reads back, the bed's
  erodibility, the water, and the soil law's constants.
- **The main risk comes first: the fold may not be a lawful target everywhere.** 46 % of the measured 16 m cells hold
  A < 2, a share that no planar or divergent hillslope gives: a hillslope N cells long has only 1/N of its cells below 2.
  The run-on routes over quarter-metre heights with a strict `drop > 0`, no pit fill and no flat routing [C]. If ties
  and pits make the plain's small areas, no law will reproduce them, and the cure belongs to the 16 m run-on (§3 R1).
  **Measure this before adopting anything** (§4 B0).

## 1. The candidates, ranked

### 1.1 The channel head from the creep–river crossing (rank 1, the regime split)

- **Equations [C][S].** Creep slope for a per-width area `x`: `S_cr = 2q/(κ + √(κ² + 4q²/S_c²))`, `q = (ρr/ρs)·e·x`.
  Here `e` is the 16 m solve's rate over the basement's erodibility (`refine.rs` ~1295). River slope:
  `S_r = (u/(K_lp·Q))^(1/n)`, `u` the rate over the bed's `k`, `Q = A·cell²·R_w`, `K_lp` = 2.2 × 10⁻⁹ and `n` = 2.2
  (Adams et al. 2020's joint law, `solve.rs`). The channel head is `A_ch`, the root of `S_cr(A·16 m) = S_r(A·256 m²·R_w)`.
- **Scaling check [S].** Perron et al. 2009 (Nature 460, 502), for `n = 1`: `Pe = K·L^(2m+1)/D` and
  `L_c = (D/K)^(1/(2m+1))`. Their model gives valley spacing `6.4·L_c ≤ λ ≤ 12.7·L_c`. At five sites they measured
  `L_c` from 4 to 46 m, `λ` from 30 to 321 m and `m` from 0.35 to 0.42. They write that `L_c²` is "approximately the
  drainage area at which the topography transitions from a concave-down, creep-dominated hillslope to a concave-up,
  stream-incision-dominated valley". Theodoratos, Seybold & Kirchner 2018 (ESurf 6, 779) eq. A8 generalises the length
  to any `m, n`. For the game's `m = 1` (Q ∝ A) and `n = 2.2`, `l_c ∝ e^(−1.2/4.2) = e^(−0.29)`: a slower lowering
  gives longer hillslopes, unlike Perron's `n = 1`, where valley spacing does not depend on the erosion rate [D].
- **Constants.** All are already the game's: Oregon's κ 0.003 m²/yr, S_c 1.25 and ρr/ρs 2 (B227 Q1); Adams' K_lp and n.
- **Inputs at 128 m.** The read-back rate and `k` (the 16 m level reads them from the drawn 128 m links:
  `HILLSLOPE_READ_BACK_K`), the node's water, and the 16 m cell size. All are held.
- **Use.** A per-cell `A_ch` splits every 16 m sub-cell into a hillslope regime and a valley regime (§2.1).
- **Risks.** At small water the joint law's river slopes are steep, so the crossing can fall where the nonlinear creep is
  near S_c. A rough reading with e = 50 m/Myr and R_w = 0.1 m/yr puts `A_ch` in the hundreds of cells [D]. That would
  contradict the measured P(A ≥ 64) = 1.8 %. B1 measures it on the tiles.

### 1.2 Specific area for unchannelled flow (rank 1, the hillslope regime's conversion)

- **Equations.** TOPMODEL's index is `x = ln(a/tan β)`, with `a` the upslope area per unit contour length. Ducharne 2009
  (HESS 13, 2399) [S]: on a raster of pixel length `C` the dimensionless index is `y = x − ln C`; "both the spatial mean
  of the dimensionless index and T₀/C are much more stable with respect to DEM resolution than their counterparts".
  The first-order shift of the mean index with grid size is this numerical `ln C`. Wolock & Price 1994 (WRR 30, 3041)
  [A] find that resolution moves the mean index mainly through `ln a`. Zhang & Montgomery 1994 (WRR 30, 1019) [A]: a
  coarser grid raises the contributing areas and lowers the slopes; 10 m is adequate.
- **For the game [D].** The 16 m law's water `rain + runoff·(A − 1)` is the run-on per unit of the cell's area. On a
  planar hillslope a point at distance `s` from the divide holds `a = s` at any resolution, so its 16 m area is
  `a/16 m`. A 128 m cell holding `A₁₂₈` (its own cells) under sheet flow has 16 m rows with
  `A₁₆ = 8·(A₁₂₈ − 1) + k`, k = 1..8: eight equal-weight quantiles from the side ratio. Today's ×64 pours the cell's
  whole inflow into one 16 m cell. That is right only for flow concentrated into a channel narrower than a cell.
- **Constants.** None.
- **Prediction (plain) [A on the brief's curve].** For a cell with `A₁₂₈` = 1 the rows hold A = 1..8, and the 16 m curve
  (0.41 at 1, ≈ 0.45 at 2, ≈ 0.5 at 3, 0.54 at 4–8) gives a mean of ≈ 0.51, against the fold's 0.445 and today's 0.753.
  For `A₁₂₈` = 2 the rows hold 9..16 and read ≈ 0.69. The plain's prediction therefore depends on its `A₁₂₈` mix, which
  B2 reads.
- **Risks.** This is flow normal to the cell's side. Diagonal and divergent flow shift the rows by tens of per cent.

### 1.3 The network's area law above the channel head (rank 1, the valley regime only)

- **Equation [2].** `P(A ≥ a) ∝ a^(−β)`. The abstract of Rodríguez-Iturbe, Ijjász-Vásquez, Bras & Tarboton 1992 (WRR 28,
  1089) gives β ≈ 0.45 for discharge. The value 0.43 appears in the text as quoted by La Barbera 1994 and in the game's
  own comment. Perera & Willgoose 1998 (WRR 34, 1335) [A] explain the CAD in three regions: hillslope flow accumulation
  at small areas, a power law from the network's scaling (exponent → 0.5 for large Tokunaga networks), and the
  outlet's boundary effect.
- **Why today's use fails [D].** The law belongs to the channel network. Truncated at one cell, it gives hillslope cells
  the network's heavy tail. Its quantiles depend on the outlet's area alone, which is why the measured spatial sd is
  ~0.01. Under Quinn's multiple flow direction (MFD) routing, used at 16 m, valley floors braid (Quinn et al. 1995 [A])
  and the fitted exponent is higher (a comparison of methods [2]). The measured 16 m tail, near 1.15 between 8 and 64
  cells, agrees with that.
- **Use.** Keep `drainage_quantiles`, but between `A_ch` and the outlet's `64·A₁₂₈`, and only for the valley share. Past
  ~2⁸ cells the canopy saturates (0.84), so the exponent matters little; the valley share matters more (§3 R4).

### 1.4 Steady soil on the hillslope, gathered soil in the valley (rank 1, the soil distribution)

- **Equations.** Production `P = P₀·e^(−h/h₀)` (Heimsath et al. 1997, as `soil.rs` holds it [2]). The soil balance at
  steady state, `(ρr/ρs)·P(h) = ∇·q`, with the steady landscape lowering at `e`, gives `∇·q = (ρr/ρs)·e`, so
  `h = h₀·max(0, ln(P₀/e))` on every steady creep cell, whatever its curvature or slope below S_c [D]. Hurst et al. 2012
  (JGR 117, F02017) eq. 5 [S]: `E = −(ρs/ρr)·D·C_HT`. Roering, Perron & Kirchner 2007's `E* = 2·C_HT·L_H/S_c` and
  `R* = S̄/S_c = (1/E*)·(√(1 + E*²) − ln(½(1 + √(1 + E*²))) − 1)` are taken as Hurst prints them (eqs. 6–7) [2]. The game's
  16 m hold `S = soil_slope(e, x)` is the integral of the same flux [C]. So the 16 m soil law, reading the curvature that
  hold made, should find `s = ln(P₀/e)` on creep cells. B0 tests this.
- **Calibration body check [S].** Grieve, Mudd & Hurst 2016 (ESPL, "How long is a hillslope?") report for the Oregon Coast
  Range erosion of 0.07–0.15 mm/yr and soils of 0.4 m on hilltops to 2 m in unchanneled valleys (citing Roering et al.
  2007), with hillslope lengths of median 89 m basin-averaged and 98 m per hillslope by hilltop flow routing. The law
  gives `0.373·ln(268/150..70)` = 0.22–0.50 m on the hillslope. On Oregon itself one 128 m cell spans about one
  ridge–valley pair (λ ≈ 2·L_H ≈ 190 m), which is below the 128 m level's Nyquist length of 256 m.
- **Inputs at 128 m.** `e` (held), P₀, h₀ and ρr/ρs (Oregon), and the gathered depth (`eco::gathered_depth_m`).
- **Prediction.** On the plain `e` is small, so the hillslope soil is deep: 1.23 m at e = 10 m/Myr. That is about
  today's 128 m capacity, so on the plain the area, not the soil, carries the bias. On the uplands `e` is larger
  (0.37 m at 100 m/Myr), so the hillslope cells are thin and only the valley share is deep: fewer crowns on the noses,
  more in the valleys. The structure follows `e`, which is the spatial variation the 0.43 set lacked.
- **Risks.** Hollows hold gathered soil below `A_ch` (colluvial hollows). Bogaart & Troch 2006 (HESS 10, 925) [S]
  measured at Plynlimon (15 m DEM) that contour curvature is skewed: the median is divergent for both headwater and
  sideslope hillslopes (−2.6 × 10⁻³ and −1.7 × 10⁻³ m⁻¹), with extreme convergence near the channels. The hollow share
  is a reading of that kind, not a law. A second risk: at very low `e`, `C_HT = 2e/κ` falls to the 16 m curvature's
  noise (σ ≈ 5.6 × 10⁻⁴ m⁻¹, `soil.rs`), so the 16 m soil reads half its plain cells as hollows [D].

### 1.5 TOPMODEL's statistical downscaling (not adoptable; corroboration only)

- **Pradhan, Tachikawa & Takara** (IAHS Publ. 303, 2006, 414–421 [S]; Hydrol. Process. 20, 1385 [2]). They downscale the
  area as `C_scaled = C_i/(N_s·I_f)`: an influence factor decays exponentially from 1 at a coarse divide to `1/N_s` at
  the catchment outlet, in `N_i/N_o`, through a "harmony factor" `H` (`e^H = 1/N_s`). Slope is downscaled by a fractal
  law with Zhang et al. 1999's fitted `D = 1.13589 + 0.08452·ln σ`. The method gives one representative value per cell,
  is keyed to a catchment outlet that a planet's tile does not have, and uses fitted constants, so it is refused. Their
  Fig. 1 shows the same effect as ours: 97 % of a 50 m DEM's cells drain under 1 km², and none do at 1 000 m.
- **Sivapalan, Beven & Wood 1987** [2] (a three-parameter gamma for the index) and **Saulnier, Obled & Beven 1997** [2]
  (soil depth tied to the index; transmissivity compensating the resolution) fit their parameters per catchment. They
  are refused under the no-fit rule.

### 1.6 Pelletier et al. 2016's global 1 km soil and regolith (not adoptable; tells us the practice)

- From the ORNL DAAC guide [S] (the JAMES paper itself [2]): hillslopes and valley bottoms are mapped at 3″ by a contour
  curvature threshold of 3 × 10⁻⁵ m⁻¹ (Pelletier 2013), and the hillslope fraction is summed into each 30″ cell. Valley
  bottoms one pixel wide get the width `w = 3 m·A^0.4` (A in km², Whipple 2004). Hillslope soil is fitted to the mean 3″
  curvature and the rainfall on CONUS-Soil, which is a fit. So the best global product computes on the fine grid; there
  is no coarse-only closure to borrow. The valley width law is usable if R4 needs it.

### 1.7 Others checked

- **Montgomery & Dietrich 1992** [M] (channel initiation `A ∝ tan⁻²θ`) needs a site constant; the game's own crossing
  (§1.1) replaces it.
- **Montgomery & Foufoula-Georgiou 1993** [2] (the slope–area rollover) is a measuring tool for B1.
- **Tucker & Bras 1998** (WRR 34, 2751) [A]: drainage density depends on the hillslope law and its thresholds. This
  supports `A_ch` varying with `e` under `n ≠ 1`.
- **Grieve et al. 2016** [S]: slope–area plots underestimate hillslope length, by an order of magnitude at the Oregon
  Coast Range. B0 should measure length by hilltop flow routing or the spectrum, not by the rollover.

## 2. The recommendation

### 2.1 The two-regime set (one joint quantile set per 128 m cell)

For each 128 m cell, with `A₁₂₈` its own MFD upslope area in 128 m cells, `A_out = 64·A₁₂₈` and `A_ch` from §1.1:

1. **Case S, sheet flow** (`A_out ≤ A_ch`): eight rows `A₁₆ = min(8·(A₁₂₈ − 1) + k, A_ch)`, k = 1..8, weight ⅛ each,
   capacity `cap_hill = capacity(h₀·max(0, ln(P₀/e)))`.
2. **Case D, dissected** (`A_ch < A_out`), with valley share `f_v`:
   - Hillslope part, weight `1 − f_v`: four midpoint quantiles uniform on `[1, A_ch]` (planar hillslopes), at `cap_hill`.
   - Valley part, weight `f_v`: four quantiles of `drainage_quantiles` truncated on `[A_ch, A_out]`, at the gathered
     capacity.
   - The valley share. For parallel planar hillslopes of length `L_H = a_ch = A_ch·16 m` draining into channels one cell
     wide, `f_v = 16/(2·L_H + 16)` [D] (Horton's `L_H = 1/(2D_d)`, as Grieve 2016 uses it [S]). Optionally widen it by
     the valley-width law (§1.6) where `w > 16 m`.
3. **Unchanged.** The bare share (B375's landslide rock and the soil law's rank), the shrubs and the wet mark stay as
   `plane_cells` reads them today. The law is read through the same `LawTable` (8–12 reads a cell; today's coarse path
   uses 8).

This adds no new constant: every number is already one of the game's laws or a calibration body. It is generic, because
it reads each body's own rate, rain and erodibility. It holds both hosts to the same fence, provided the quantiles are
computed in `Gf` as `drainage_quantiles` already is.

### 2.2 What it should change (to be confirmed by bench)

- **Plain.** Case S with deep hillslope soil, so the bias falls from +0.31 toward about +0.06 if its cells hold
  `A₁₂₈` ≈ 1. The rest is the fold's own A < 2 cells (R1).
- **Uplands.** Case D. Thin hillslope soil on `1 − f_v` of the cells and wet, deep valleys on `f_v`. The cell mean should
  stay near today's 0.54–0.56, with spatial structure following `e` and `A₁₂₈`.

## 3. Risks

- **R1, the truth's own small areas.** P(A < 2) is 46 % at 16 m, while a planar hillslope N cells long gives 1/N. Two
  candidate causes [C]:
  - (a) Ties and pits in the quarter-metre 16 m heights stop Quinn's routing. `runon_cells` passes nothing without a
    strict drop, with no pit fill and no flat routing. A 0.25 m step over 16 m is a 1.6 % slope, so a plain ties often.
  - (b) The 16 m creep hold is a per-point slope cap from single-flow tree areas, not a diffusion, so it does not smooth
    across the tree's branches. The 16 m ground may then be corrugated at the point graph's scale, far below Perron's
    6.4–12.7 `L_c`.

  If either holds, the fold is partly an artefact and no published law will match it. The cure would be in the 16 m
  run-on: published flat routing (Garbrecht & Martz 1997; Barnes, Lehman & Mulla 2014) or depression filling (Planchon &
  Darboux 2001), all [M]. That moves the near view, so it needs the owner's word.
- **R2, `A_ch` may be large.** The joint law's small K_lp may put the crossing at hundreds of cells, giving case S nearly
  everywhere and long sheet hillslopes, against the measured CAD. Measure first (B1).
- **R3, the valley exponent under MFD.** No published value exists for Quinn's routing. Use D8's 0.43–0.45 or 0.5
  (Perera & Willgoose) and report the sensitivity. Fitting the tile's own exponent would be a tuning knob, which is
  refused.
- **R4, the valley share.** Planar-parallel geometry ignores hollows (gathered soil below `A_ch`) and MFD's lateral
  spread in valley floors, so it may undercount the deep, wet share. A hollow fraction from Bogaart & Troch's skew is a
  reading, not a law.
- **R5, steady state.** The uniform hillslope depth assumes the 16 m ground stands in its creep steady state and that the
  16 m soil law reads its curvature cleanly. At low `e` the curvature noise dominates (§1.4).
- **R6, rows and geometry.** Case S assumes flow normal to the cell's side. The case S/D switch is sharp at
  `A_out = A_ch`; blend over the octave around `A_ch` so no line follows the switch (B233).
- **R7, joint versus separate.** Area and soil co-vary (valleys wet and deep, noses dry and thin). Separate
  distributions would bias the mean of a nonlinear law, so §2.1 keeps them joint.

## 4. The bench plan

All of it is read-only with the cluster down. It runs on the stored plain/uplands 128 m tile (all 64 16 m tiles held),
the N least-relief tiles that `canopy_levels` finds, and one mountain tile. It goes in a sibling of
`crates/bins/examples/canopy_levels.rs`, which is uncommitted in the working tree, or extends it once its author
agrees.

- **B0, the truth's anatomy, per 128 m cell, before any law.**
  1. Share of 16 m cells with no strictly lower neighbour (pits; flats in ties) inside the run-on window.
  2. The MFD CAD and the 16 m solve's single-flow CAD.
  3. Ridge–valley spacing by the 2-D spectrum's peak (Perron 2009's method) and hillslope length by hilltop flow routing
     (Grieve 2016).
  4. The 16 m soil potential on creep-held points against `ln(P₀/e)`.
  5. The joint histogram of (run-on class × capacity bucket), which is the fold's own quantile set.

  **Gate:** if (1) explains the plain's A < 2 mass, stop and bring the run-on's flats and pits to the owner (R1).
- **B1, the channel head.** `A_ch` from §1.1 per cell, against each tile's slope–area rollover and the share of
  creep-held points (the solve counts `on_soil`).
- **B2, variants scored against the 16 m fold, all through the same `LawTable` path:**

  | Variant | What it reads |
  |---|---|
  | (a) control | today's ×64 |
  | (b) control 2 | today's 0.43 quantiles |
  | (c) | the side-ratio rows alone (§1.2), with today's 128 m soil |
  | (d) | (c) plus the steady hillslope soil (§1.4) |
  | (e) | the full two-regime set (§2.1) |
  | (e′) | (e) at β 0.5 |

  For each variant report: the plain's and uplands' means, per-cell RMS, spatial sd and its correlation with the fold,
  and the residual binned by `A₁₂₈`, by `e` and by B0's pit share.
- **B3, renders** at the descent's poses (rungs 7–9), paired with today's, for the owner's look.

## Sources (as reached)

- Ducharne 2009, HESS 13, 2399: https://hess.copernicus.org/articles/13/2399/2009/ [S]
- Perron, Kirchner & Dietrich 2009, Nature 460, 502 (copy:
  https://geodynamicsprogram.whoi.edu/wp-content/uploads/sites/14/2018/10/Perron09_75803.pdf) [S]
- Theodoratos, Seybold & Kirchner 2018, ESurf 6, 779: https://esurf.copernicus.org/articles/6/779/2018/ [S]
- Hurst, Mudd, Walcott, Attal & Yoo 2012, JGR 117, F02017 (Edinburgh repository PDF) [S]
- Grieve, Mudd & Hurst 2016, ESPL, "How long is a hillslope?" (NORA PDF) [S]
- Bogaart & Troch 2006, HESS 10, 925: https://hess.copernicus.org/articles/10/925/2006/ [S]
- Pradhan, Tachikawa & Takara 2006, IAHS Publ. 303, 414–421 (iahs.info PDF) [S]
- Pelletier et al. 2016 dataset guide, ORNL DAAC 1304 [S, the guide]
- Rodríguez-Iturbe et al. 1992; Perera & Willgoose 1998; Wolock & Price 1994; Zhang & Montgomery 1994; Quinn, Beven &
  Lamb 1995; Tucker & Bras 1998 [A/2]
