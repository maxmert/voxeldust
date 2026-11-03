# Review B (technical) of "The fine level on every body" — revision 1

Reviewed 2026-11-03 on branch `perf` at `15024ca`, against `docs/investigation/2026-11-03/fine_level_every_body_design.md`.
Documents only. No code was written, nothing was built or run, and no store or cluster was opened.

**What was checked.** Every `path:line` the draft cites in `crates/terrain/src/fine/*`, `craters.rs`, `solve.rs`, `body.rs`,
`artifact.rs`, `bins/src/fine_source.rs`, `client/src/artifact_book.rs` and `client-render/src/terrain.rs`. Its arithmetic was
redone. Two sources were read:
- Minton et al. 2019 in full text (arXiv:1902.07746, extracted locally);
- Fassett et al. 2021 (LPSC, the VIPER degradation-age abstract), which cites Fassett & Thomson 2014 and gives the
  scale law.

Fassett & Thomson 2014 itself was not opened. Its numbers here come from two independent secondary sources that agree, so they
are marked UNVERIFIED-PRIMARY.

**Labels.**
- CODE: read in the code this session.
- SOURCE: read in a source this session.
- ARITH: arithmetic redone here (a short script in the scratchpad, not kept).
- INFERENCE: this review's reasoning.
- UNVERIFIED: not opened.

**Verdict.**
- **The cure of the gate is sound.** That covers deleting `applies`, the zero-water rule on a fully dry tile, and nothing new
  crossing.
- **The crater family is not buildable as written.** Its D term would erase the moon's small craters (finding 1). Its κ is
  used outside its calibration. Four of its "unchanged" macro laws are not right below 16 km: the production slope, the
  saturation share, Pike's complex depth, and the age draw.
- **The 16 m operator and the mixed wet/dry case need rules the draft does not give.**
- **Totals:** 1 BLOCKING, 10 MAJOR, 16 MINOR.

---

## A. What checks out (no action)

- **The gate.** `applies(sea_m) = sea_m != DRY_M` (CODE `fine/read.rs:110-112`), `DRY_M = i16::MIN` (`artifact.rs:163`).
  - It has exactly eight readers (CODE): `bins/src/fine_source.rs:471`, `body.rs:1466`, `artifact.rs:1409`, `artifact.rs:1508`,
    `client/src/artifact_book.rs:208`, `:276`, `:454`, and `client-render/src/terrain.rs:3793`.
  - `has_water = words.water_km3 > 0` (`solve.rs:3276`).
- **`sea_m` reads.** There are 35 lines in `fine/*.rs`: 29 outside tests, two of them in the bench-only `l3.rs`. The draft's
  "34" is close enough.
- **Q = 0 in today's code: the draft's qualitative claim is CONFIRMED.**
  - `steady_pass` and `round_slopes`/`integrate` (CODE `l1.rs:431-480`) always clip the slope to `TAN_REPOSE` when the flow is
    floored at `f64::MIN_POSITIVE`. So every point stands at its receiver plus 0.70·link: 35° cones and ridges rise from the
    domain's exits, its dry ends or its lowest rim point (`l1.rs:355-371`, `:1429-1490`).
  - At 16 m, `river_slope` returns `f64::MAX` for `q ≤ 0` (`refine.rs:80-86`) and `steady` clips it to tan 35°
    (`refine.rs:448-458`).
  - The rate read-back samples only links with `q > 0` and falls back to `U0_LAND` (`l2.rs:126-141`).
  - The rise then reads into no slope, so B80's node-mean condition cannot be met. The draft's §2.3 conclusions hold; one
    figure is wrong, see finding m1.
- **The macro's dry handling.**
  - The dry tree (CODE `lakes.rs:1730-1745`): every pit ends the water.
  - The rows' rain is 0 when the body is dry or airless (`climate.rs:57`, `:739`; `seasons/chain.rs:1326-1331`).
  - The moon's full solve (`solve.rs:4481-4520`): no cut, eight talus passes, six outlets in the routing.
  - `MacroSolve::datum_z` (`solve.rs:2922-2930`) already separates the datum from the sea.
- **The crater constants as coded** (CODE `craters.rs:77-131`):
  - Neukum `a, b, c` = 5.44·10⁻¹⁴, 6.93, 8.38·10⁻⁴. These are the published lunar chronology constants.
  - Gault's 1.54·D⁻², which is Minton et al.'s `0.385 r⁻²` (SOURCE).
  - The screening, Pike's coefficients, `D_t = 15 km·1.62/g`, the two-node floor and the additive stamp.
  - The draft quotes all of these correctly.
- **§2.5 table.** ARITH-confirmed:
  - screening floors 250 m and 330 m;
  - `D_t` 2.47 km, 73.6 km and 1.92 km;
  - edges 1 216, 68 and 1 408;
  - tile counts 138 624 / 8.87 M, 486 / 27 744 and 185 856 / 11.9 M.
- **§3.4 counts.** ARITH-confirmed:
  - 1 262 craters at or over 512 m in a 4 295 km² moon tile;
  - 0.18 of the area per octave with the ejecta;
  - the net profile volume `πR²D(0.036 − 0.082)`;
  - about 90 m of mean lowering, integrated continuously from 64 m to 16.4 km.
- **The band.** `fine_law` = tan 35° × `node_m` × √½ = 4 055 m on any 8 192-cell node (CODE `body.rs:1460-1478`).
- **Pike's fresh rim slope.** `2(d+h)/R` = 0.944, which is 43° (ARITH).
- **κ figures for the draft's own inputs.** With κ = 5.5 m²/Myr over 5 Gyr (ARITH): √(2κt) = 235 m, and τ = 27 / 0.11 / 0.028
  for 64 m / 1 km / 2 km.
- **The moon's 128 m level cost.** 486 tiles × 1–3 s = 8–24 core-minutes (ARITH).
- **No SL6 ask.** Only finished tiles cross (B85, B88). The client never solves, so the fine family runs on the shard alone.

---

## B. Findings

### 1. BLOCKING — the crater ages make D erase the moon's fine craters (§3.4 "formation age", §3.5)

**Evidence.**
- `formation_age_yr(retention, u)` draws each kept crater's age from the production function over its retention
  (CODE `craters.rs:376-397`). The moon's retention is its whole age, 5 Gyr (`home.rs:96`; one plate, no rain).
- With Neukum's chronology (ARITH):
  - N(5 Gyr) = 60.8 per km² for D ≥ 1 km;
  - N(4.2) = 0.24, N(4.0) = 0.063, N(3.0) = 0.0026.
- So the **median formation age is 4.90 Gyr**. 99.6 % of the fine craters are older than 4.2 Gyr, and 1 in 24 000 is younger
  than 3 Gyr.
- At 5 Gyr the moon sits at the saturation cap (`density_per_km2` binds, `craters.rs:166-186`). The visible population is
  therefore an EQUILIBRIUM: the craters young enough to still be countable.

**What is wrong.**
- D = κ·t with these ages gives every crater under about 500 m a τ far past the visibility limit. It is erased (Minton et al.
  2019: countable only while `K/r² < 0.17`, SOURCE eq. 7–10).
- The 1–2 km craters come out near-limit, not "mostly fresh". So the moon would draw its saturated-equilibrium count as almost
  entirely smoothed bowls.
- That contradicts both the cap the family stamps and §3.5's own claim "This is the lunar equilibrium's shape of the record".
- The flux history makes it worse. Degradation scales with the impact rate (Soderblom 1970; Minton et al. 2019 §1.3, SOURCE:
  "the rate of diffusive degradation should be proportional [to] the rate of crater production"). A crater formed 4.5 Gyr ago
  has seen 740 times the impacts of the last 3 Gyr (ARITH, N(4.5)/N(3.0)).

**Fix.** Split the age law by regime, both per (seed, cell, octave):
- **Saturated** (production over the retention at or over the cap at this size):
  - stamp the cap's count;
  - draw each crater's normalised degradation state `τ = K/r²` uniformly in `[0, K_v,1]`, with `K_v,1 = 0.17`
    (Minton et al. 2019 eq. 10, `γ = 2`; r is the radius). The uniform draw is an INFERENCE: constant recent production and a
    constant degradation rate give uniform ages over the visible lifetime;
  - no age and no κ are needed. The Moon is the calibration body of `K_v,1` (B41).
- **Production-limited** (a young or eroding surface):
  - ages as today, within the retention;
  - `K = κ_eff(D) · t_3Gyr · N(t)/N(3 Gyr)`, which weights the 3 Gyr calibration by the flux (finding 2).
- **Check.** The bench checks the resulting d/D against Minton et al.'s fit `d/D = a²/(τ + b)²` with a = 0.07, b = 0.15
  (eq. 8, SOURCE), from 0.218 fresh to 0.050 at the visibility limit.

### 2. MAJOR — κ is a km-scale, 3-Gyr mean applied from 64 m to 16 km over 5 Gyr (§3.5, Q3)

**Evidence.**
- Fassett & Thomson 2014 fit mare craters 0.8–5 km across and give κ ≈ 5.5 m²/Myr averaged over the last ~3 Gyr.
  This is UNVERIFIED-PRIMARY; the same value and range are stated by both:
  - Fassett et al. 2021, the LPSC VIPER abstract, ref. [13] (SOURCE);
  - the O'Brien & Byrne PSJ summary (search result).
- Fassett et al. 2021 also state the published scale law, citing Fassett et al. 2018 (LPSC 49 #1502) and Minton et al. 2019
  (SOURCE): **`κ_eff = κ_1km · D^0.9` (D in km)**. They add: "effective diffusivity … is scale-dependent (anomalous diffusion)".
- O'Brien & Byrne 2021 (JGR Planets 126, e2020JE006634) find about 0.1 m²/Myr at 8 m (SOURCE, as cited). D^0.9 gives 0.07.
- Minton et al. 2019 §2.2 (SOURCE): a constant, size-independent degradation rate with the small craters' steep production
  (η = 3.2) gives an equilibrium slope "significantly shallower than the observed β ∼ 2".

**What is wrong.**
- The draft's single κ is about 12 times too high at 64 m (κ_eff = 0.46 m²/Myr) and 12 times too low at 16 km (68 m²/Myr)
  (ARITH).
- The value draft revision 1 marked UNVERIFIED is in fact right at 1 km: 5.5, over 0.8–5 km, over ~3 Gyr.
- "Complex craters have small τ" no longer holds. A 10 km crater formed 4 Gyr ago reaches τ ≈ 0.13 (ARITH).

**Fix.** Use `κ_eff(D) = 5.5 m²/Myr · (D/1 km)^0.9`, with the Moon as calibration body (B41). Weight time by the production
function as in finding 1. State that it holds only inside its calibration (8 m–5 km, the maria). The 16 km end is an
extrapolation, to be read against the 16–60 km macro craters on the bench.

### 3. MAJOR — Q3 option (ii) is not a law a tile can evaluate (§3.5, Q3)

**Evidence (SOURCE, Minton et al. 2019).**
- The degradation function is `K_d(ř) = K_d,1 ř^ψ` (eq. 23), applied uniformly over a circle of radius `f_e ř` and summed over
  every LATER crater in a sequential Monte Carlo landscape model (CTEM).
- Proximal-only CTEM gives `K_d,1 = 0.27`, ψ = 2, `f_e` = 1. That predicts `n_eq,1 = 0.058`, seven times the observed value.
- Matching Apollo 15 needs distal degradation with `f_e ≳ 50` plus a heterogeneous ray pattern. Otherwise the result is
  "anomalous jumps" or "halos".

**What is wrong.**
- A crater's state then depends on every later crater within up to 50 radii. With ψ + 2 > η, that sum is dominated by the
  largest craters, so it reaches across the whole body. It also depends on random rays.
- That is not a pure function of a tile's neighbourhood, and "build it if it reproduces the Moon" cannot be met per tile.
- Option (i), a constant κ, is the model Minton et al. show gives the wrong equilibrium slope (finding 2).

**Fix.** Re-word Q3. Use Minton et al.'s CLOSED FORMS rather than the per-crater function:
- the visibility function (eq. 7–10: `K_v = 0.17 r²`);
- d/D(K) (eq. 8);
- the equilibrium (eq. 30–32), as a reading of the stamped count.

Use `κ_eff(D)` (finding 2) only in the production-limited regime. Recommend this and drop the CTEM-style function.

### 4. MAJOR — the size distribution "unchanged" below 1 km is not the published one (§3.4, §5 step 3)

**Evidence.**
- The generator's `SFD_SLOPE = 2` is the project's own number ("02 §4.7", CODE `craters.rs:84-86`), not Neukum's.
- Minton et al. 2019 (SOURCE) fit the Neukum production function at r < 500 m (D < 1 km) as `n = 4.3 r^-3.2`, so η = 3.2,
  and note the NPF is "shallow ∼2 km < r < ∼30 km".
- The empirical saturation of 5 % of geometric matches Hartmann 1984 near D = 1 km (`n = 0.0064 r^-1.83`, SOURCE). That line
  is 3.0 % at 64 m and 7.6 % at 16 km (ARITH).
- The maria's small-crater equilibrium is 2.2 % (Apollo 15, 10 m < r < 50 m, `n_eq,1 = 0.0084`; SOURCE). Xiao & Werner 2015
  give 0.69–3.9 % (SOURCE, as quoted).

**What is wrong.**
- A −2 production against a −2 cap saturates every size at once. Real surfaces reach equilibrium from the small end upward.
- On a production-limited surface the 64 m count is about 27 times too low relative to 1 km: (0.064)^-1.2 (ARITH). That
  affects the home planet's kept craters and any young plate.
- On the saturated moon the 64 m count is 1.7 times Hartmann's line and 2.3 times Apollo 15's.

**Fix.** Use the NPF's own shape below 1 km, or state it as a named simplification with its measured error. Make the
saturation share size-dependent by Hartmann's line, which is a published law with the Moon as calibration body. Show both on
the step-3 reading against Apollo 15's 2.2 %.

### 5. MAJOR — Pike's complex depth and rim are lunar laws; with `D_t ∝ 1/g` the shape jumps at D_t (§3.4, §3.7)

**Evidence.** The macro never met this: every macro crater is at least 16 km and complex. CODE `craters.rs:107-131`,
`shape_of` at `:243-268`. The jumps at the transition (ARITH):

| Body | g | D_t | Depth, simple → complex | Rim, simple → complex |
|---|---|---|---|---|
| Desert world | 12.65 m/s² | 1.92 km | 0.38 km → 1.27 km (×3.3) | 69 m → 306 m (×4.4) |
| Home planet | 9.818 m/s² | 2.48 km | 0.50 km → 1.37 km (×2.8) | 89 m → 339 m (×3.8) |

**What is wrong.** `1.044·D^0.301` is the Moon's complex depth. It is continuous with the simple law only where `D_t` is the
Moon's 15 km. Above `D_t` on these bodies the craters are deeper than the simple ones just below. That is a discontinuity in
the shapes the fine family stamps and the opposite of what is observed: complex craters are shallower than an extrapolated
bowl.

**Fix.**
- Join the complex law to the simple one at the body's own `D_t`: `d = 0.2·D_t·(D/D_t)^0.301`, and the same for the rim with
  0.399.
- Alternatively, adopt a published gravity-scaled complex law with its calibration body (UNVERIFIED which one).
- Apply the fix in `shape_of` for the macro too; the macro's ≥ 16 km craters on these bodies move once.

### 6. MAJOR — the 16 m operator with F = the start ground is not zero, and the 128 m stamp does not cancel (§3.1)

**Evidence (CODE).**
- The 16 m raster is `out = drawn + (law − CR(boxmean₁₂₈(law)))` (`refine.rs:565-620`). Under §3.2 a dry 16 m point's law is
  its base, which is the drawn 128 m ground (`refine.rs:213-217`, `l2.rs:213`).
- **What is wrong (first part).**
  - Dry, `out = 2·drawn − CR(boxmean(drawn))`. That is an unsharp mask of the 128 m ground: it doubles the curvature term
    `≈ h²/24 · ∇²z` with h = 128 m.
  - Around a 512 m crater stamped at 128 m it reaches about 2.5 m in the bowl, and more at the rim's kink (ARITH:
    curvature 3.7·10⁻³ m⁻¹ × 683 m²).
- **What is wrong (second part).**
  - The 128 m level point-samples each crater at its cells.
  - The 16 m level removes the BOX means of its own crater raster.
  - The two differ by the same curvature term, so "the big craters' 128 m part cancels" is only approximate. The difference
    shows as a step at the rung 6 → 7 swap, which G-MEAN measures.

**Fix.**
- A point with no water contributes zero F detail at 16 m: its law equals its own coarser version.
- Stamp the 128 m crater raster as box means of the analytic profile over each 128 m cell (rule M), so the 16 m operator
  subtracts exactly what the 128 m tile holds.

### 7. MAJOR — the mixed wet/dry case is discontinuous and tile-dependent (§3.2, §2.3 "latent case", §5 G-SEAM)

**Evidence (CODE).**
- A point's water is a Gaussian of rain over 7 × 7 nodes plus the rim inflows (`l1.rs:287-299`, `:343-352`). q is that water
  accumulated down the domain's own tree.
- The half step still steps every held node's rise (`l1.rs:495-506`).
- Wet points read those rises through the same Gaussian (`l1.rs:416-427`, `:452-465`).

**What is wrong.**
- **The law is discontinuous at q → 0⁺.** At tiny q it gives threshold cones (any finite U/K·q → ∞). At q = 0 it gives the
  start ground. Wherever wet and dry points meet, the ground jumps between the two forms.
- **Membership depends on the domain.** Whether a point is wet depends on rim inflows that differ between neighbouring tiles'
  domains. So two tiles can disagree in their overlap by a whole landform, and the cut may find no agreeing path.
- **The rise solve leaks.** A fully dry node's rise is still stepped by its mean (which no rise moves), and runs to its floor
  `MIN_POSITIVE` (log −708). Wet neighbours read it through the Gaussian and flatten.
- **The test case is trivial.** G-SEAM is planned only on the moon, which is fully dry: F there is a pure function of
  position, so the seam is trivial.

**Fix.**
- State the front's law: dry membership by the node's own rain row, so it is domain-independent, or a continuous limit.
- Hold a dry node's rise and leave it out of the Gaussian.
- Make step 1 print the count. If it is not zero, run G-SEAM on a mixed stand.
- Note two facts for step 1:
  - `climate.rs` clamps wet bodies' rain to `P_MIN_MM_YR = 1` ("a logarithm cannot hold zero", `solve.rs:57-59`);
  - but the seasons chain writes 0 where the column is empty (`seasons/chain.rs:1326-1331`).
  So zero-rain rows on the home planet are possible. Count rows, not just points.

### 8. MAJOR — "U = 0" is a fact on the moon, not on the desert world (§2.3, §3.2, §3.6, §3.7)

**Evidence.**
- The desert world's pinned stands include "basin floor / folded belt" and "basin floor / rift basalt"
  (CODE `bins/src/stands.rs:136-140`). So it has plates, raised belts and oceanic crust.
- With no rain the macro solve keeps its ranges at the peak law and the 0.70 talus (`solve.rs:138-147`).

**What is wrong.**
- "The steady state needs U = 0" holds where nothing was raised. A dry raised range's steady form under mass wasting is the
  threshold landscape, which is the lim q → 0⁺ the draft dismisses.
- The start ground draws the range as 8 km-smooth Catmull-Rom domes. "The unique choice" (§2.3) is a selection, not a
  uniqueness result.
- The plate clock binds on the desert world's basalt, so §3.7's "kept for the age" does not hold there.
- The plate count marked UNVERIFIED is answerable from the stands.

**Fix.** State what a dry raised range is at the fine level. Either:
- a law, such as threshold hillslopes held to the node mean; or
- OUT by name for the owner's word, as aeolian forms are.

Correct §3.7's desert-world row for the plate clock.

### 9. MAJOR — fine craters on a wet body sit on a drainage that never saw them (§3.1 item I, Q2)

**Evidence (CODE).**
- Under the game's rule the carve reads the tree and flow of the settled law heights `h` (`l1.rs:1791-1797`, the carve call at
  `:1849-1866`).
- The water map spreads node levels and standing waters from the 8 km world and the lake list (`l1.rs:1880-1890`, B115).
- A crater stamped after F is a closed bowl that neither F's tree nor the lake list knows.
- Retention keeps about 0.63 craters of 250 m–16 km per home 128 m tile, on basement at the land's mean rain (ARITH from
  `craters.rs:300-375`, 423 mm/yr).

**What is wrong.**
- A river channel crossing a kept bowl ends in a dry pit, or the bowl is wet with no lake record.
- The macro stamps its craters BEFORE its rivers run (CODE `craters.rs:5-9`, `solve.rs:3286-3297`); the draft reverses that
  order.
- About half the home planet's land tiles would change under Q2 "yes". That contradicts the framing in §4.3 and Q8 that most
  tiles return the same bytes.

**Fix.** Give Q2 a hydrological rule: the bowl routed or filled to its spill by W11's law, or the alternative ("none where
q > 0"). Re-state the changed-tile count as ARITH.

### 10. MAJOR — the threshold is held per 1-D profile, not on the stamped ground (§3.5, §3.6)

**What is wrong.**
- Each profile is relaxed to tan 35° and then stamped additively. The sum of two overlapping walls can reach about twice that
  slope.
- At saturation the overlap is the norm: about 0.18 coverage per octave over eight octaves (ARITH, §3.4).
- So "fresh craters … held at the threshold" (§3.6) does not hold.
- "Conserving volume" on a radial profile needs annulus weights (r·dr). The macro's equal-share talus (`solve.rs:138-142`) is
  not volume-conserving on a radial grid.
- Physically the collapse comes at formation, so relax first, then degrade.

**Fix.** Relax first with r-weighted volume conservation. Then run one volume-conserving 2-D talus pass, the macro's rule, on
the stamped raster, inside the raster margin so the cut still finds agreement. Or measure the steepest link (§5 step 2) and
state what is accepted.

### 11. MAJOR — the stability bound is wrong for the axisymmetric operator (§3.5 "Well-posed")

**Evidence (ARITH).** In the explicit radial scheme the centre node's update is `h₀ += 4κΔt/Δr²·(h₁ − h₀)`, because
∇²h → 2h_rr at r = 0. Stability there needs **`Δt ≤ Δr²/(4κ)`**; the interior nodes need Δr²/(2κ).

**What is wrong.**
- At the draft's bound the centre's amplification factor is −1: a persistent oscillation at every bowl's floor.
- The grid's extent and its outer boundary condition are not stated. At τ = 27 the profile spreads about 7R (√(2τ)).
- The bound is a numerical-scheme limit, not "a limit that is a law" (B23 item 1).

**Fix.**
- Use `Δτ ≤ Δx²/4` with x = r/R.
- Extend the grid to at least 2R + 4√(2τ_max)·R, with zero flux at the edge. Or use an implicit (Crank–Nicolson) step.
- Bound τ_max by the visibility limit (finding 1). With 0.17, the table only needs τ up to about 1.
- Keep B39's halved-step reading.

---

### Minor findings

**m1. MINOR — §2.3's ARITH is not what the code computes.**
- Problem:
  - `K·tiny` = 2.2·10⁻⁹ × 2.2·10⁻³⁰⁸ = 4.9·10⁻³¹⁷ is SUBNORMAL. `Gf::ln_fine` reads the exponent field as normal
    (CODE `gf.rs:293-320`) and returns −709.09, not −728.33.
  - So the least slope is exp((−708.4 + 709.1)/2.2) = 1.37, not about 8 500.
  - In `steady_pass` the quotient `up/(K·tiny)` overflows to +∞ (`l1.rs:442`), and `ln_fine(+∞)` returns 709.78, a finite
    number.
  - The conclusion (always clipped to 0.70) stands, but these are latent numeric hazards.
- Fix: correct the ARITH. The dry rule must branch on `q == 0` before any of these words. Consider making `ln_fine` refuse
  subnormal and infinite inputs.

**m2. MINOR — §2.1's radius range and example are wrong.**
- Problem:
  - With `top = bitlen(ceil(n/62) − 1)` (CODE `seed/src/ladder.rs:62-80`), the node is exactly 2¹³ cells for every top ≥ 13.
    That means N ≥ 31·2¹³, so R ≳ **161.7 km**, not 323 km.
  - A 200 km body gets N = 311 296 = 38·2¹³, node 8 192, and nests. The draft's "77·2¹²" uses top 12.
  - At top ≤ 12, odd q mostly fails: for example 31·2¹² picks a 7 936-cell node.
  - The finish also needs a node of at least 2¹¹ cells. L2's band is 2^(k−7) − 8 > 0 (`level.rs:108-130`, `stitch::BLEND`).
  - Above about 10.7 Mm the node is 2¹⁴, which nests, or not, depending on q.
- Fix: correct the range in §2.1 and Q6.

**m3. MINOR — the sea-test list is incomplete, and the datum split is optional.**
- Problem:
  - Also reading the datum as the sea: `refine.rs:221` (the 16 m outlets `base ≤ 0`) and `bins/src/fine_source.rs:207` (the
    far list).
  - On a dry body every outlet stands at its base under §3.2 anyway, so these are hygiene, not correctness.
  - Keeping `DRY_M` as the datum is numerically safe: heights over −32 768 m fit in the quarters' i32, and `far.rs`'s i16
    output is absolute.
  - The client holds `ArtifactHead`, not `Artifact` (`artifact_book.rs:48`, `:1287`), so `datum_m()` must exist on the head.
- Fix: name the minimal alternative (delete `applies` and keep the datum) beside the split, with its risk: 30-odd sites.

**m4. MINOR — the moon's tiles are partial at every face edge.**
- Problem: the moon's edge is 68 = 8·8 + 4. It is the first production body whose 128 m tiles are partial at every face
  edge; home is 1 216 = 152·8 and the desert world is 1 408 = 176·8. `finish.rs` supports short tiles (`own_square`,
  `:48-53`), but only tests exercised them.
- Fix: name the partial tile in G-SEAM.

**m5. MINOR — G-MEAN is read on the wrong statistic.**
- Problem: §3.4 reads G-MEAN on the body mean (90 m). Under the bowl of a fresh 16 km fine crater a node's mean is about
  1.3 km below its row (ARITH). That is about 0.16 px by B84's ratio, still under a pixel.
- Fix: read per node.

**m6. MINOR — Pike's depth is probably measured from the rim crest.**
- Problem: Pike 1977's `d = 0.196 D` is, as this review reads it, rim crest to floor; Minton et al. likewise use 0.218 fresh,
  rim to floor (SOURCE). The profile puts 0.2D under the old surface plus a 0.036D rim (CODE `craters.rs:285-287`), which is
  0.236D rim to floor: 18 % deeper, and part of the 43°. This is pre-existing macro, and UNVERIFIED against Pike's text.
- Fix: check Pike's definition before the fine family inherits it.

**m7. MINOR — the kept counts step at the size boundary on wet bodies.**
- Problem: the macro's retention reads the pre-climate rain (CODE `solve.rs:3286-3296`). The fine family reads the final
  rows' rain (§3.4), so the kept size distribution steps at 16 384 m.
- Fix: measure it, or read one rain.

**m8. MINOR — Q5's scale is not computable from the rows.**
- Problem: Q5's "share of the stamped depth its centre node still holds" needs the node's height before the stamp, which the
  rows do not hold. The macro craters' finer part also needs D, which is unstated.
- Fix: define both, or drop the scaling.

**m9. MINOR — the lower bounds and what vanishes on foot.**
- Problem:
  - The lower bounds are 4 cells (512 m and 64 m), against 2 cells for Nyquist.
  - Craters of 256–511 m exist at rungs 4–6 and vanish at rung 7.
  - On foot the moon has no crater under 64 m, with no 4 m level (B104) and no noise allowed (B81 Q1).
- Fix: state both for the owner's look (Q7).

**m10. MINOR — determinism details.**
- Problem and fix:
  - Fix the stamp's order (for example octave, then cell id), because a `Gf` sum is not associative.
  - Name one power for the whole family: `profile_m` uses `Gf::powf` (`craters.rs:283`), the fine levels `powf_fine`.
  - Build the table as a pure function.
  - Since the shard alone solves (B85), "both hosts" reduces to the codec plus the server pin gate on two machines.
  - Consider a Poisson count per cell rather than floor plus a Bernoulli draw, and add a G-GRID reading on the crater
    centres.

**m11. MINOR — costs left out of §4.4.**
- Problem:
  - The whole moon at 16 m: 27 744 × 1–3 s = 7.7–23 core-hours.
  - The desert world: 52–155 core-hours at 128 m and 3 300–9 900 at 16 m (ARITH).
  - The FINE_VERSION bump re-solves every stored home tile. State that count × 3–6 s.
  - L2_VERSION's bump is redundant: the 16 m input word already folds FINE_VERSION (CODE `tile.rs:77-87`).
- Fix: add these rows.

**m12. MINOR — the empty far list is an untested path.**
- Problem: the far lake list on a dry body is empty, and that path is untested (`fine_source.rs:924-950`). Check that the
  shard stores and ships it and that the client's B116 fold and its "complete" (B123's loading screen) accept it.
- Fix: test it.

**m13. MINOR — ice worlds with air pass today's gate.**
- Problem: ice worlds with air have `water_km3 > 0`, because `water_inventory_m3` keeps water only with air
  (`physics/src/worldgen/charter.rs:406-418`). They pass today's gate, and if their chain's rain is 0 the cone case is LIVE
  there.
- Fix: include one in step 1's census.

**m14. MINOR — the desert world's plate clock.** Rift basalt is oceanic crust (CODE `craters.rs:327-345`), so the plate clock
applies (see finding 8).

**m15. MINOR — the radius quoted for the desert world.** It is the look radius, 7 393 km. The ladder radius is about
7 343 km (N = 11 534 336). The edge and tile counts are unchanged.

**m16. MINOR — macro-crater degradation is unstated.** The macro craters' finer part (Q5) also needs D at `κ_eff(16–60 km)`,
and §3.4 does not say so.

---

## C. The corrected degradation constants and forms

| Quantity | Value and form | Source | Status |
|---|---|---|---|
| Diffusion | `∂h/∂t = κ∇²h`; degradation state `K = ∫κ dt′`, `∂h/∂K = ∇²h` | Minton et al. 2019, Icarus 326:63-87, eq. 4–6 | SOURCE (full text) |
| κ at 1 km | **≈ 5.5 m²/Myr**, mare craters D = 0.8–5 km, averaged over the last ~3 Gyr | Fassett & Thomson 2014, JGR Planets 119:2255-2271 | UNVERIFIED-PRIMARY. Stated identically by Fassett et al. 2021 (LPSC, VIPER ages, ref. [13]) and by O'Brien & Byrne 2022 (PSJ, doi 10.3847/PSJ/ac9130), as quoted |
| Scale law | **`κ_eff = κ_1km · D^0.9`**, D in km: 0.46 at 64 m, 3.0 at 512 m, 10.3 at 2 km, 68 m²/Myr at 16.4 km | Fassett et al. 2018 (LPSC 49 #1502) and Minton et al. 2019, as stated in Fassett et al. 2021 eq. 2 | SOURCE (secondary); the 2018 abstract not opened |
| Small scale | about 0.1 m²/Myr at 8 m | O'Brien & Byrne 2021, JGR Planets 126, e2020JE006634 | as cited; D^0.9 gives 0.07 |
| Time | degradation ∝ crater production (the flux), not time: `K ∝ ∫ production` | Soderblom 1970 (JGR 75:2655-2661); Minton et al. 2019 §1.3 | SOURCE |
| Visibility | `K_v(r) = K_v,1 r^γ`, **`K_v,1 = 0.17`, γ = 2** (r the radius, m), from d/D 0.218 fresh to 0.050 | Minton et al. 2019 eq. 7–10 | SOURCE |
| Shape vs state | `d/D = a²/(K/r² + b)²`, a = 0.07, b = 0.15 (simple crater, linear diffusion) | Minton et al. 2019 eq. 8 | SOURCE |
| Per-crater function | `K_d(ř) = K_d,1 ř^ψ` over radius `f_e ř`. Proximal CTEM: `K_d,1 = 0.27`, ψ = 2, `f_e` = 1, which gives n_eq 0.058 (×7 too many). Observed: needs `f_e ≳ 50` with rays | Minton et al. 2019 eq. 23, §3.1, §3.3–3.4 | SOURCE; not a per-tile law (finding 3) |
| Equilibrium (maria) | `n_eq = 0.0084 r⁻²` (β = 2), **2.2 % of geometric** `0.385 r⁻²`, for 10 m < r < 50 m; Fit 2 β = 1.8 | Minton et al. 2019 §1.1, Fig. 2 | SOURCE |
| Small-crater production | `n_p = 4.3 r^-3.2` (η = 3.2) for r < 500 m, Apollo 15 at 3.54 Gy | Minton et al. 2019 §1.1 (fit to Neukum et al. 2001) | SOURCE |
| Empirical saturation | Hartmann 1984 `n = 0.0064 r^-1.83` (3.0 % at 64 m, 4.8 % at 1 km, 7.6 % at 16 km); Xiao & Werner 2015 0.69–3.9 %; Gault 1970 1–10 % | as quoted in Minton et al. 2019 | SOURCE |

**The draft's revision-1 numbers against these.**
- Right: 5.5 m²/Myr; the 0.8–5 km range; ~3 Gyr; the Apollo 15 2.2 %.
- Wrong: one κ at every size; time in place of the flux; Q3's option (ii) as a buildable per-crater law; the age draw on a
  saturated surface (finding 1).

---

## D. UNVERIFIED in this review

- Fassett & Thomson 2014's own table and its DOI. Its numbers come from two agreeing secondary sources.
- Fassett et al. 2018 (LPSC 49 #1502), the primary source of D^0.9.
- Pike 1977's definition of depth (m6).
- A published gravity-scaled complex-crater law for finding 5's alternative.
- The uniform degradation-state draw in finding 1. It is INFERENCE, not a statement of Minton et al.
- Whether the seasons chain leaves zero-rain rows on the home planet or on an ice world with air (findings 7 and m13).
