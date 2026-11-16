# Eroding low land drawn as steep hills at 16 m: two defects and the missing creep law (D-TERRAIN-20)

Research for ruling B253, read-only (the code read; arithmetic and a small steady-state model in
`scratchpad/hillslope_law/`, `composite.py`; sources read or their abstracts). Marks: [C] code; [A] arithmetic/model;
[H] the project's history; [S] a source or its abstract; [M] from memory, to check. The companion for DEPOSITIONAL plains
is `lowland_fill_research.md`: where the rivers laid rock, the alluvial fill. This note is for ERODING low land (platform 1
and newland 3 of the graded front's stands hold no laid rock; the basin between two ranges, m1034).

## 0. In brief

- At 128 m platform 1 is rolling hill country (bench: 21 % of cells over 5°, none over 15°); the walker's steep slopes
  come from the 16 m level. There every point takes the joint river law at its own drainage area — about 1/64 of a 128 m
  cell's — so slopes near divides come out ~6.6× the 128 m level's: ~35° at platform 1's divides, every hilltop a sharp
  crest (steepest at the divide, never convex), and B96's form adds that relief onto the drawn ground. [C][A]
- TWO DEFECTS amplify it [C]:
  1. **ERODIBILITY COUNTED TWICE.** `l2::flow` reads the rate back from the drawn 128 m links as `K_lp·Q·Sⁿ` (no bed
     erodibility; `l2.rs` ~136) — which is `U/k₁₂₈`, since the 128 m form was solved with the bed's `k` (`l1.rs`
     `steady_pass`) — and the 16 m steady form divides by the 16 m point's `k` again
     (`refine.rs` `river_slope(s.rate[c] / k, q[c])`, the beds path). 16 m slopes come out `k^(−1/2.2)` too steep: ×1.59
     sandstone, ×1.88 limestone, ×2.99 granite, ×4.32 quartzite. A slip from B202 (both levels took `k`; the read-back did
     not). Confirmed in the code 2026-11-15.
  2. **THE ROCK LAW LIFTS THE 35° THRESHOLD ON LOW LAND.** The cap is `hold.greater(cycle)`; the failure-cycle hold is read
     for the hillslope's relief on the drawn ground, under Culmann's vertical height on low land (17–62 m by family), where
     `tan_at` returns vertical and the cycle slope `(3·90° + φ)/4` ≈ 73°.
- Modelled 16 m ground at platform 1 [A]: median slope 23° (78 % of cells over 15°); with the two defects 36–51°. Earth's
  low eroding uplands (the Piedmont, the Ozarks, the Flint Hills) sit mostly under 10–15° [M].
- **THE MISSING LAW: soil creep below the channel head.** Roering, Kirchner & Dietrich 1999 and Roering, Perron & Kirchner
  2007: the nonlinear flux `q = K_h·S/(1 − (S/S_c)²)` carrying a steady hillslope's load `(ρ_r/ρ_s)·E·x`; each point takes
  the gentler of the creep slope and the river law's, so the channel head emerges where they cross (Perron, Kirchner &
  Dietrich 2009). Its calibration is the project's one soil body already (`soil.rs`: Oregon's `K_h` 0.003 m²/yr, `S_c` 1.25,
  ρ_r/ρ_s 2; B227), and the code holds the piece: `refine::SoilLaw`, `soil_slope`, the steady form's soil path — skipped
  whenever the bed law is on (the game's 16 m solve always has it on).
- **THE MOUNTAINS** stay as the owner judged them where erosion is fast (creep never binds at 16 m above ~96 m/Myr; the tile
  is byte-identical there); crystalline mountains read today at ~9 m/Myr (a generator-26 reading, to re-read) would round
  their crests over ~160 m and halve their 16 m detail — the owner's look decides. Needles and walls (B97's cure) should not
  return: no pinned channel points, creep only lowers a slope, 1.25 is never a cap, B96's form kept; the 4 m bench of this
  same form (2026-10-17) showed none.
- **COST:** a 16 m-only change — `L2_VERSION` 11, only the 16 m tiles re-solve (~18 s each, on demand near viewers); no
  128 m tile moves, no new data crosses (SL6, SL10 kept); +5–15 % a pass [A].

## 1. The creep's rate (the load-bearing condition)

The creep reads the absolute erosion rate; nothing read it before. The fine levels apply Adams et al.'s coefficient `K_lp`
to the bed's relative erodibility `k` (shale ≈ 1), while the macro solve applies it to the crystalline basement, its
calibration body (`k_b` = 21/256 ≈ 1/12). So the rate the creep reads is `E = U_f / k_b`, with `U_f = K_lp·k₁₂₈·Q·Sⁿ` read
back (defect 1 cured). `E` is per node and smooth: no bed stripes; the creep/river boundary follows the drainage (B233).

## 2. Candidate laws

| Law | Form | Calibration | Verdict |
|---|---|---|---|
| Culling 1960, linear creep [M] | `q = −D∇z`; steady hilltop curvature `(ρ_r/ρ_s)E/D` | D | the same as Roering's below the critical gradient |
| Roering, Kirchner & Dietrich 1999; Roering, Perron & Kirchner 2007, EPSL 264:245 [S] | `q = D·S/(1 − (S/S_c)²)`; steady closed form; convex at low E, planar near S_c at high E | `soil.rs`: D 0.003 m²/yr, S_c 1.25, ρ ratio 2, P₀ 268 m/Myr (Oregon, B227) | **recommended**; coded as `soil_slope` |
| Perron, Kirchner & Dietrich 2009, Nature 460:502 [S] | a Péclet-like number of river incision against creep sets valley spacing and channel heads | D/K | the coupling's ground |
| Montgomery & Dietrich 1988/1992 [M]; Tarolli 2009 (A·S² ≥ 500 m²) | an area–slope channel-head threshold | an empirical constant | refused: pinned hillslope points made walls and needles at 4 m (2026-10-15); with n = 2.2 the river law's own profile places no head |
| Gabet et al. 2021, JGR-ES 126 [S] | hilltop curvature and D ∝ √E, insensitive to climate (6–1 373 m/Myr) | its coefficients unread | a variant for D; halves the change on mountains |
| Hurst et al. 2012, JGR 117 F02017 [S] | curvature–E | D | a measuring stick |
| Heimsath et al. 1997, 2012 [S] | soil production; no sudden switch to bare rock (2012) | P₀ | the bare/soil reading |
| DiBiase et al. 2010 [S] | hillslope angle tracks E to ~300 m/Myr, then saturates | — | supports the transition near 100 m/Myr |

## 3. Recommended formulation (`refine::steady`, the beds path)

`S = min( river_slope(U_f / k₁₆, q).lesser(cap), soil_slope(E, ℓ, S_c) )`, with `ℓ` the area per unit contour width
(`accumulate(area)/√own`, as the soil path already computes), `cap` as today (on slow land the creep slope is the smaller,
so the 73° cycle cap stops mattering there), B97's outlets, the half step, the settle law, the rock envelope and B96's raster
unchanged; `l2::flow` multiplies each read-back link by the 128 m point's erodibility (defect 1). B97's "the same law at both
levels" would then want the creep at 128 m too — it binds there only where E is under ~1 m/Myr; with the world move
(FINE_VERSION 17), on the owner's word.

## 4. Bench

Step 0 (attribution, no world change): each stand's rate, `k₁₂₈`, the anchored E, the share of 16 m points where the river
slope passes 35° and where the cycle cap binds; two switch runs — the double count off, the cap at tan 35°. Step 1, behind a
switch, variants: (1) the double count cured; (2) cured + creep, constant D; (3) cured + creep, D ∝ √E. Defect stands:
platform 1–2, newland 1–3 (`home_front8`), m1034 (today). Controls: today's newland 3, hull 17, hull 19, the eight mountain
stands of B211/B212. Readings: E and the channel-head length; the share of points the creep sets; cell slopes P50/P90/P99
and shares over 5–65°; detail RMS; hilltop curvature; `soil.rs`'s bare share; passes and tile time; B84's cell means;
seams; teeth; links over 63°; straight lines (B233). Renders in the textured game drawing at the same poses, captioned per
variant; the owner chooses (B246, B71). Predictions [A]: platform 1's median 23° → 4–11°; channel heads at ℓ* ≈ 240 m
(shale) to 1.2 km (granite).

## 5. Uncertainties

The absolute rates (the planet reads ~100× under Earth for similar forms, 2026-10-17; the basement anchor explains ≤ 12×);
D constant or ∝ √E (Gabet's coefficients unread); the model (a jittered grid, a scaled drawn-ground proxy, a 3.2 km domain;
its mountain numbers qualitative); soil against bare rock by P₀ is contested (Heimsath 2012); creep may soften flat-lying
cap-rock escarpments on slow land (B206). It does not cure the 128 m relief and spacing (B94's exit depth): platform 1 from
200 m will still read as rolling hills, now gentle.

## 6. Sources

- Roering, Perron & Kirchner 2007 — https://data.zhenzhi.com/details/1/877775068
- Perron, Kirchner & Dietrich 2009 — https://planetarygeoscience.uchicago.edu/doc/Perron_et_al_2009.pdf
- Gabet et al. 2021 — https://scholarworks.sjsu.edu/faculty_rsca/2571 (EGU21 abstract:
  https://meetingorganizer.copernicus.org/EGU21/EGU21-12536.html)
- Hurst et al. 2012 — https://www.pure.ed.ac.uk/ws/files/8252430/PDF_Using_Hilltop_Curvature...2012.pdf
- Heimsath, DiBiase & Whipple 2012 — https://www.nature.com/articles/ngeo1380
- DiBiase et al. 2010 — https://pure.psu.edu/en/publications/landscape-form-and-millennial-erosion-rates-in-the-san-gabriel-mo/
- Grieve, Mudd & Hurst 2016 — https://nora.nerc.ac.uk/id/eprint/515170/
- From memory [M]: Earth's low-upland slope shares, Culling 1960, Montgomery & Dietrich's areas.
